/**
 * Configuration sécurisée Node-RED pour AgriPredict.
 * L'interface d'administration exige une authentification (adminAuth).
 */
module.exports = {
  flowFile: "flows.json",
  credentialSecret:
    process.env.NODERED_CREDENTIAL_SECRET || "change-me-in-production-agripredict",
  adminAuth: {
    type: "credentials",
    users: [
      {
        username: process.env.NODERED_ADMIN_USER || "admin",
        // Générer un hash bcrypt avec : docker run --rm nodered/node-red node-red admin hash-pw
        password:
          process.env.NODERED_ADMIN_PASSWORD_HASH ||
          "$2b$08$zZWtXTja0fB1pzD4sHCMyOCMYz2Z6dNbM6tl8sJogENOMcxWV9DN.",
        permissions: "*",
      },
    ],
  },
  httpNodeRoot: "/",
  uiPort: process.env.PORT || 1880,
  editorTheme: {
    page: { title: "AgriPredict · Node-RED Ops" },
  },
};
