const express = require("express");
const axios = require("axios");

const router = express.Router();
const ML_API_URL = process.env.ML_API_URL || "http://127.0.0.1:5000";

// MULTIPLE ROUTE PREDICTION
router.post("/predict-multiple", async (req, res) => {
    try {
        const response = await axios.post(
            `${ML_API_URL}/predict-multiple`,
            req.body
        );
        res.json(response.data);
    } catch (error) {
        console.error("Multiple ML Prediction Error:", error.message);
        res.status(500).json({
            status: "error",
            message: error.message,
            flaskResponse: error.response?.data || null
        });
    }
});

module.exports = router;
