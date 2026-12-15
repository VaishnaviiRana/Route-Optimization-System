/* =========================================================
   WAYFINDER - ROUTE OPTIMIZATION SYSTEM
   OpenStreetMap + OSRM + Random Forest ML Model
========================================================= */

document.addEventListener("DOMContentLoaded", () => {

    // GET HTML ELEMENTS

    const routeForm = document.getElementById("routeForm");
    const optimizeButton = document.getElementById("optimizeButton");
    const resultsContainer = document.getElementById("results");

    const sourceInput = document.getElementById("source");
    const destinationInput = document.getElementById("destination");

    const queryTimeInput = document.getElementById("queryTime");
    const dayInput = document.getElementById("day");
    const preferenceInput = document.getElementById("preference");

    if (!routeForm || !optimizeButton || !resultsContainer) {
        console.error("WAYFINDER: Required elements not found.");
        return;
    }


    // SAFE HTML

    function escapeHTML(value) {
        return String(value).replace(/[&<>"']/g, character => {
            const entities = {
                "&": "&amp;",
                "<": "&lt;",
                ">": "&gt;",
                '"': "&quot;",
                "'": "&#039;"
            };

            return entities[character];
        });
    }


    // FORMAT TRAVEL TIME

    function formatPredictedTime(minutes) {

        const roundedMinutes = Math.round(Number(minutes));

        if (!Number.isFinite(roundedMinutes) || roundedMinutes < 0) {
            return "Unavailable";
        }

        if (roundedMinutes < 60) {
            return `${roundedMinutes} min`;
        }

        const hours = Math.floor(roundedMinutes / 60);
        const remainingMinutes = roundedMinutes % 60;

        return `${hours} hr ${remainingMinutes} min`;
    }


    // CALCULATE ARRIVAL TIME

    function calculateReachTime(departureTime, travelMinutes) {

        const [hours, minutes] = departureTime.split(":").map(Number);

        const totalMinutes =
            (hours * 60) + minutes + Math.round(Number(travelMinutes));

        const arrivalHours = Math.floor(totalMinutes / 60) % 24;
        const arrivalMinutes = totalMinutes % 60;

        return (
            String(arrivalHours).padStart(2, "0") +
            ":" +
            String(arrivalMinutes).padStart(2, "0")
        );
    }


    // STEP 1: GET LOCATION COORDINATES

    async function getCoordinates(location) {

        const url =
            `https://nominatim.openstreetmap.org/search?format=jsonv2&limit=1&q=${encodeURIComponent(location)}`;

        const response = await fetch(url, {
            headers: {
                "Accept": "application/json"
            }
        });

        if (!response.ok) {
            throw new Error("Unable to connect to the location service.");
        }

        const data = await response.json();

        if (!data.length) {
            throw new Error(`Location not found: ${location}`);
        }

        return {
            lat: Number(data[0].lat),
            lon: Number(data[0].lon),
            name: data[0].display_name
        };
    }


    // STEP 2: GET ALTERNATIVE ROUTES

    async function getRoutes(source, destination) {

        const url =
            `https://router.project-osrm.org/route/v1/driving/` +
            `${source.lon},${source.lat};${destination.lon},${destination.lat}` +
            `?overview=full&geometries=geojson&alternatives=true&steps=false`;

        const response = await fetch(url);

        if (!response.ok) {
            throw new Error("Unable to retrieve routes.");
        }

        const data = await response.json();

        if (data.code !== "Ok" || !data.routes.length) {
            throw new Error("No driving routes were found.");
        }

        return data.routes;
    }


    // STEP 3: GET ML PREDICTIONS

    async function getMLPredictions(routes, queryTime, day, preference = "balanced") {

        const [hours, minutes] = queryTime.split(":").map(Number);

        const querytime_min = (hours * 60) + minutes;

        const requestBody = {

            routes: routes.map(route => ({
                distance_m: route.distance,
                duration_s: route.duration
            })),

            querytime_min: querytime_min,
            dayofweek: day,
            preference: preference

        };

        console.log("REQUEST SENT TO ML MODEL:", requestBody);

        const response = await fetch(
            "http://localhost:3000/api/ml/predict-multiple",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(requestBody)
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.message ||
                data.flaskResponse?.message ||
                "Unable to get predictions from the ML model."
            );
        }

        if (
            data.status !== "success" ||
            !Array.isArray(data.routes) ||
            data.routes.length === 0
        ) {
            throw new Error("The ML model did not return valid route predictions.");
        }

        console.log("ML MODEL RESPONSE:", data);

        return data;
    }


    // STEP 4: DISPLAY ROUTES

    function displayRoutes(
        routes,
        mlData,
        source,
        destination,
        queryTime,
        day
    ) {

        // CONNECT ROUTES WITH THEIR PREDICTIONS

        const predictedRoutes = routes.map((route, index) => {

            const prediction = mlData.routes.find(
                item => item.route_number === index + 1
            );

            if (!prediction) {
                throw new Error(
                    `ML prediction missing for route ${index + 1}.`
                );
            }

            return {
                ...route,
                mlPrediction: prediction
            };

        });


        // SORT ROUTES BY RECOMMENDATION SCORE THEN TRAVEL TIME

        predictedRoutes.sort((a, b) => {

            const scoreDiff =
                Number(b.mlPrediction.recommendation_score ?? 0) -
                Number(a.mlPrediction.recommendation_score ?? 0);

            if (scoreDiff !== 0) {
                return scoreDiff;
            }

            return Number(a.mlPrediction.predicted_travel_time) -
                   Number(b.mlPrediction.predicted_travel_time);

        });


        const fastestRoute = predictedRoutes[0];


        // CREATE ONE CARD FOR EACH ROUTE

        const routeCards = predictedRoutes.map((route, index) => {

            const distance = (route.distance / 1000).toFixed(2);

            const travelMinutes =
                Number(route.mlPrediction.predicted_travel_time);

            const predictedTime =
                formatPredictedTime(travelMinutes);

            const reachTime =
                calculateReachTime(queryTime, travelMinutes);

            const recommended = index === 0;

            const outsideRange =
                route.mlPrediction.outside_training_distance_range;

            const congestionLevel =
                route.mlPrediction.congestion_level || "Medium";

            const congestionClass =
                `congestion-${congestionLevel.toLowerCase()}`;

            const recScore =
                route.mlPrediction.recommendation_score !== undefined
                    ? `${route.mlPrediction.recommendation_score}/100`
                    : "N/A";


            return `

                <article class="route-card ${recommended ? "recommended" : ""}">

                    <!-- CARD HEADER -->

                    <div class="route-card-header">

                        <div>

                            <span class="route-label">
                                ${recommended ? "YOUR BEST ROUTE" : `ROUTE ${index + 1}`}
                            </span>

                            <h3>ROUTE ${index + 1}</h3>
                        </div>

                        <div class="route-badges">

                            <span class="congestion-badge ${congestionClass}">
                                <i class="fa-solid fa-traffic-light"></i>
                                ${escapeHTML(congestionLevel)} Traffic
                            </span>

                            ${recommended ? `

                                <span class="recommended-badge">
                                    <i class="fa-solid fa-circle-check"></i>
                                    RECOMMENDED
                                </span>

                            ` : ""}

                        </div>

                    </div>


                    <!-- TRAVEL TIME -->

                    <div class="route-time-section">

                        <div class="route-time">
                            ${predictedTime}
                        </div>

                        <small>ESTIMATED TRAVEL TIME</small>

                    </div>


                    <!-- STARTING POINT AND DESTINATION -->

                    <div class="route-locations">

                        <div class="location-box">

                            <i class="fa-solid fa-location-dot"></i>

                            <div>
                                <small>STARTING POINT</small>

                                <strong>
                                    ${escapeHTML(sourceInput.value.trim())}
                                </strong>
                            </div>

                        </div>


                        <i class="fa-solid fa-arrow-right location-arrow"></i>


                        <div class="location-box">

                            <i class="fa-solid fa-flag-checkered"></i>

                            <div>
                                <small>DESTINATION</small>

                                <strong>
                                    ${escapeHTML(destinationInput.value.trim())}
                                </strong>
                            </div>

                        </div>

                    </div>


                    <!-- JOURNEY DETAILS -->

                    <div class="route-details-grid">

                        <div class="route-detail-item">

                            <i class="fa-solid fa-road"></i>

                            <div>
                                <small>TOTAL DISTANCE</small>
                                <strong>${distance} km</strong>
                            </div>

                        </div>


                        <div class="route-detail-item">

                            <i class="fa-solid fa-clock"></i>

                            <div>
                                <small>DEPARTURE</small>
                                <strong>${escapeHTML(queryTime)}</strong>
                            </div>

                        </div>


                        <div class="route-detail-item">

                            <i class="fa-solid fa-brain"></i>

                            <div>
                                <small>PREDICTED TIME</small>
                                <strong>${predictedTime}</strong>
                            </div>

                        </div>


                        <div class="route-detail-item">

                            <i class="fa-solid fa-flag"></i>

                            <div>
                                <small>ESTIMATED ARRIVAL</small>
                                <strong>${reachTime}</strong>
                            </div>

                        </div>

                        <div class="route-detail-item">

                            <i class="fa-solid fa-star"></i>

                            <div>
                                <small>RECOMMENDATION SCORE</small>
                                <strong>${escapeHTML(recScore)}</strong>
                            </div>

                        </div>

                        <div class="route-detail-item">

                            <i class="fa-solid fa-gauge-high"></i>

                            <div>
                                <small>CONGESTION RISK</small>
                                <strong>${escapeHTML(congestionLevel)}</strong>
                            </div>

                        </div>

                    </div>


                    ${outsideRange ? `

                        <div class="training-warning">

                            <i class="fa-solid fa-triangle-exclamation"></i>

                            Outside training distance range

                        </div>

                    ` : ""}

                </article>

            `;

        }).join("");


        // DISPLAY RESULTS

        resultsContainer.innerHTML = `

            <div class="results-header">

                <div>

                    <span class="results-label">
                        WAYFINDER ROUTE ANALYSIS
                    </span>

                    <h2>Your alternative routes.</h2>

                </div>

                <div class="best-time">

                    <span>FASTEST ESTIMATED TIME</span>

                    <strong>
                        ${formatPredictedTime(
                            fastestRoute.mlPrediction.predicted_travel_time
                        )}
                    </strong>

                </div>

            </div>


            <!-- MAP -->

            <div class="route-map-container">

                <h3>Explore Your Routes</h3>

                <p>Compare the available routes on the map.</p>

                <div id="routeMap"></div>

            </div>


            <!-- ROUTE CARDS -->

            <div class="route-results">

                ${routeCards}

            </div>

        `;


        resultsContainer.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });


        // STEP 5: INITIALIZE MAP

        const mapElement = document.getElementById("routeMap");

        if (mapElement && typeof L !== "undefined") {

            const map = L.map("routeMap");


            // MAP TILES

            L.tileLayer(
                "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
                {
                    attribution: '&copy; OpenStreetMap contributors'
                }
            ).addTo(map);


            // ROUTE COLOURS

            const routeColors = [
                "#00bcd4",
                "#ff9800",
                "#9c27b0",
                "#4caf50"
            ];


            // SOURCE MARKER

            L.marker([source.lat, source.lon])
                .addTo(map)
                .bindPopup(
                    "Starting Point: " + escapeHTML(sourceInput.value)
                );


            // DESTINATION MARKER

            L.marker([destination.lat, destination.lon])
                .addTo(map)
                .bindPopup(
                    "Destination: " + escapeHTML(destinationInput.value)
                );


            // DRAW ROUTES

            const allCoordinates = [];

            predictedRoutes.forEach((route, index) => {

                const coordinates = route.geometry.coordinates.map(point => [
                    point[1],
                    point[0]
                ]);


                const routeLine = L.polyline(coordinates, {

                    color: routeColors[index % routeColors.length],

                    weight: index === 0 ? 7 : 5,

                    opacity: index === 0 ? 1 : 0.7

                }).addTo(map);


                routeLine.bindPopup(

                    `${index === 0 ? "Recommended Route" : "Alternative Route"} - ` +
                    `Distance: ${(route.distance / 1000).toFixed(2)} km - ` +
                    `Estimated Time: ${formatPredictedTime(
                        route.mlPrediction.predicted_travel_time
                    )}`

                );


                allCoordinates.push(...coordinates);

            });


            // AUTOMATIC MAP ZOOM

            if (allCoordinates.length > 0) {

                map.fitBounds(allCoordinates, {
                    padding: [40, 40]
                });

            }

        }

    }


    // STEP 6: FORM SUBMISSION

    routeForm.addEventListener("submit", async (event) => {

        event.preventDefault();


        const sourceName = sourceInput.value.trim();

        const destinationName = destinationInput.value.trim();

        const queryTime = queryTimeInput.value;

        const day = Number(dayInput.value);

        const preference = preferenceInput ? preferenceInput.value : "balanced";


        if (!sourceName || !destinationName) {
            alert("Please enter both locations.");
            return;
        }


        if (sourceName.toLowerCase() === destinationName.toLowerCase()) {
            alert("Starting point and destination cannot be the same.");
            return;
        }


        if (!queryTime) {
            alert("Please select your departure time.");
            return;
        }


        const originalButton = optimizeButton.innerHTML;

        optimizeButton.disabled = true;

        optimizeButton.innerHTML = `
            <span>Analyzing Routes...</span>
            <i class="fa-solid fa-spinner fa-spin"></i>
        `;


        resultsContainer.innerHTML = `

            <div class="route-loading">

                <i class="fa-solid fa-route"></i>

                <span>
                    Finding locations, calculating routes and
                    predicting travel times...
                </span>

            </div>

        `;


        try {

            // GET SOURCE COORDINATES

            const source = await getCoordinates(sourceName);


            // GET DESTINATION COORDINATES

            const destination = await getCoordinates(destinationName);


            // GET ROUTES

            const routes = await getRoutes(source, destination);


            console.log("SOURCE:", source);
            console.log("DESTINATION:", destination);
            console.log("OSRM ROUTES:", routes);


            console.table(routes.map((route, index) => ({

                Route: index + 1,

                Distance_KM: (route.distance / 1000).toFixed(2),

                OSRM_Time_Minutes: (route.duration / 60).toFixed(2)

            })));


            // GET ML PREDICTIONS

            const mlData = await getMLPredictions(
                routes,
                queryTime,
                day,
                preference
            );


            console.log("ML PREDICTIONS:", mlData);


            console.table(mlData.routes.map(route => ({

                Route: route.route_number,

                Distance_KM: route.distance_km,

                Predicted_Time_Minutes: route.predicted_travel_time

            })));


            // UPDATE HERO JOURNEY CARD

            const journeySource =
                document.getElementById("journey-source");

            const journeyDestination =
                document.getElementById("journey-destination");


            if (journeySource) {
                journeySource.textContent = sourceName;
            }


            if (journeyDestination) {
                journeyDestination.textContent = destinationName;
            }


            // DISPLAY ROUTES

            displayRoutes(
                routes,
                mlData,
                source,
                destination,
                queryTime,
                day
            );

        }


        catch (error) {

            console.error("WAYFINDER ERROR:", error);

            resultsContainer.innerHTML = `

                <div class="route-error">

                    <i class="fa-solid fa-triangle-exclamation"></i>

                    <div>

                        <strong>Unable to analyze routes</strong>

                        <p>${escapeHTML(error.message)}</p>

                        <p>
                            Please check that both Flask and Node.js
                            servers are running.
                        </p>

                    </div>

                </div>

            `;

        }


        finally {

            optimizeButton.disabled = false;

            optimizeButton.innerHTML = originalButton;

        }

    });


    console.log("WAYFINDER Route Finder Loaded Successfully!");

});