"""Windows or Linux camera bridge for an AgriPredict server."""

import argparse
import os
import re
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlparse

import httpx


def camera_frames(source: str, interval: float):
    import cv2

    device = int(source) if source.isdecimal() else source
    while True:
        if isinstance(device, int):
            camera = cv2.VideoCapture(device)
        else:
            camera = cv2.VideoCapture(device, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 7000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 7000
            ])
        try:
            next_capture = monotonic()
            while camera.isOpened():
                success, frame = camera.read()
                if not success:
                    break
                if monotonic() < next_capture:
                    continue
                next_capture = monotonic() + interval
                captured_at = datetime.now(UTC)
                height, width = frame.shape[:2]
                if max(height, width) > 1280:
                    scale = 1280 / max(height, width)
                    frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
                encoded, image = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if encoded:
                    yield "capture.jpg", image.tobytes(), captured_at
        finally:
            camera.release()
        print("Caméra indisponible. Reconnexion dans 5 secondes.", flush=True)
        sleep(5)


def demo_frames(path: Path, interval: float):
    image = path.read_bytes()
    while True:
        yield path.name, image, datetime.now(UTC)
        sleep(interval)


def run(args):
    url = f"{args.api.rstrip('/')}/api/v1"
    with httpx.Client(timeout=20) as client:
        if args.demo_image:
            response = client.get(f"{url}/model")
            response.raise_for_status()
            if response.json()["mode"] != "demo":
                raise ValueError("L’envoi d’images de démonstration exige le mode simulation.")
            frames = demo_frames(args.demo_image, args.interval)
        else:
            frames = camera_frames(args.source, args.interval)
        with closing(frames) as captures:
            for count, (filename, image, captured_at) in enumerate(captures, start=1):
                try:
                    response = client.post(
                        f"{url}/cameras/{args.camera}/frames",
                        data={"captured_at": captured_at.isoformat(), "plot": args.plot},
                        files={"image": (filename, image)},
                    )
                    response.raise_for_status()
                    capture = response.json()
                    camera = capture["camera"]
                    label = "Analyse incertaine" if camera["uncertain"] else camera["label"]
                    print(f"{camera['id']} · {label}", flush=True)
                    if capture["alert"]:
                        print(f"Alerte créée · {capture['alert']['id']}", flush=True)
                except httpx.HTTPStatusError as error:
                    print(f"Capture refusée par l’API (HTTP {error.response.status_code}).", flush=True)
                    if error.response.status_code < 500:
                        raise
                except httpx.RequestError:
                    print("Impossible de joindre l’API. Reprise à la prochaine capture.", flush=True)
                if args.max_frames is not None and count >= args.max_frames:
                    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Envoyer des captures de caméra à AgriPredict.")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--camera", required=True)
    parser.add_argument("--plot", required=True)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--demo-image", type=Path)
    options = parser.parse_args()
    options.source = os.getenv("AGRIPREDICT_CAMERA_SOURCE", "0")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", options.camera):
        parser.error("--camera attend de 1 à 64 lettres, chiffres, tirets ou traits de soulignement.")
    if not 1 <= options.interval <= 240 or not 1 <= len(options.plot.strip()) <= 100:
        parser.error("--interval doit valoir 1 à 240 secondes et --plot contenir de 1 à 100 caractères.")
    if options.max_frames is not None and options.max_frames < 1:
        parser.error("--max-frames doit être positif.")
    if not options.demo_image and not (
        options.source.isdecimal() or urlparse(options.source).scheme in {"rtsp", "rtsps"}
    ):
        parser.error("AGRIPREDICT_CAMERA_SOURCE doit contenir un index USB ou une adresse RTSP.")
    try:
        run(options)
    except KeyboardInterrupt:
        print("\nCapture arrêtée.")
    except (ImportError, OSError, ValueError, httpx.HTTPError) as error:
        parser.exit(1, f"Agent caméra arrêté ({type(error).__name__}).\n")
