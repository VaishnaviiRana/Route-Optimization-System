const express = require("express");
const axios = require("axios");

const router = express.Router();

// Existing single-route prediction
router.post("/predict", async (req, res) => {
    try {
        const response = await axios.post(
            "http://127.0.0.1:5000/predict",
            req.body
        );

        res.json(response.data);

    } catch (error) {
        console.error("ML API Error:", error.message);

        res.status(500).json({
            status: "error",
            message: error.message,
            flaskResponse: error.response?.data || null
        });
    }
});

// Multiple-route prediction
router.post("/predict-multiple", async (req, res) => {
    try {
        const response = await axios.post(
            "http://127.0.0.1:5000/predict-multiple",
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