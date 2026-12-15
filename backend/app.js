const express = require("express");
const cors = require("cors");
const mlRoutes = require("./routes/mlRoutes");
const app = express();
app.use(cors());
app.use(express.json());
const routeRoutes=require("./routes/routeRoutes");
app.get("/", (req, res) => {
    res.send("🚀 Welcome to Route Optimization System");
});
app.get("/api/health", (req, res) => {
    res.json({
        status: "success",
        message: "Backend is working!",
        version: "1.0.0"
    });
});
app.use("/api/routes", routeRoutes);
app.use("/api/ml", mlRoutes);
module.exports = app;