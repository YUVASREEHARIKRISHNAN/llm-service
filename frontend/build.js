// Runs on Vercel at build time: writes the backend URL from the API_URL environment variable.
const fs = require("fs");
const url = (process.env.API_URL || "http://localhost:8000").replace(/\/$/, "");
fs.mkdirSync("public", { recursive: true });
fs.writeFileSync("public/config.js", "window.APP_CONFIG = " + JSON.stringify({ API_URL: url }) + ";\n");
