const express = require("express");
const router = express.Router();

router.get("/", (req, res) => {
    res.json({
        status: "success",
        message: "Backend is working!",
        version: "1.0.0"
    });
});

module.exports = router;