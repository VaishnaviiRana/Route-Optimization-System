const express = require("express");
const axios = require("axios");

console.log("ML ROUTES LOADED");

const router = express.Router();


// SINGLE ROUTE PREDICTION

router.post("/predict", async (req, res) => {

    try {

        const response = await axios.post(
            "http://127.0.0.1:5000/predict",
            req.body
        );

        res.json(response.data);

    } catch (error) {

        console.error("ML API Error:", error.message);
        console.error("ML API Response:", error.response?.data);

        res.status(500).json({
            status: "error",
            message: error.message,
            flaskResponse: error.response?.data || null
        });

    }

});


// MULTIPLE ROUTE PREDICTION

router.post("/predict-multiple", async (req, res) => {

    try {

        console.log("Multiple route prediction request received");

        const response = await axios.post(
            "http://127.0.0.1:5000/predict-multiple",
            req.body
        );

        console.log("ML predictions received successfully");

        res.json(response.data);

    } catch (error) {

        console.error("Multiple ML Prediction Error:", error.message);
        console.error("Flask Response:", error.response?.data);

        res.status(500).json({
            status: "error",
            message: error.message,
            flaskResponse: error.response?.data || null
        });

    }

});


module.exports = router;