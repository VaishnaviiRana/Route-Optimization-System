const express = require("express");

const router = express.Router();

// Route optimization endpoint
router.post("/", (req, res) => {
    const { source, destination } = req.body;

    res.json({
        status: "success",
        source: source,
        destination: destination,
        message: "Route request received successfully!"
    });
});

module.exports = router;