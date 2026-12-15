
// Radiators available in the dashboard
const rooms = {
    rad_living: { name: "Living Room" },
    rad_bedroom: { name: "Bedroom" }
};

const temperatureIds = [
    "roomTemp", "supplyTemp", "returnTemp", "coolingTemp", "outdoorTemp"
];

function clearTemperatures() {
    temperatureIds.forEach(id => {
        document.getElementById(id).textContent = "N/A";
    });
}

// Chart starts empty; all measurements come from Flask.
// If the Chart.js CDN is unavailable, the rest of the dashboard still works.
const temperatureChart = typeof Chart === "function" ? new Chart(
    document.getElementById("temperatureChart"), {
        type: "line",
        data: {
            labels: [],
            datasets: [
                { label: "Supply temperature", data: [], borderColor: "#e67e22" },
                { label: "Return temperature", data: [], borderColor: "#2980b9" }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            elements: {
                line: { tension: 0, borderWidth: 2 },
                point: { radius: 0, hoverRadius: 5 }
            },
            scales: {
                y: { title: { display: true, text: "Temperature (°C)" } },
                x: {
                    title: { display: true, text: "Time" },
                    ticks: { maxTicksLimit: 8, maxRotation: 0, minRotation: 0 }
                }
            }
        }
    }
) : null;

const roomSelect = document.getElementById("roomSelect");
let selectedPeriod = 24;

// Format temperature values

function formatTemperature(value) {
    if (!Number.isFinite(value)) {
        return "N/A";
    }

    return value.toFixed(1) + " °C";
}

// Load latest measurement from Flask API

let latestRequestId = 0;

async function loadLatestMeasurement(radiatorId) {
    const requestId = ++latestRequestId;

    try {
        const response = await fetch(
            "/api/latest?radiator_id=" + encodeURIComponent(radiatorId),
            { cache: "no-store" }
        );

        if (!response.ok) {
            throw new Error("Could not load measurement");
        }

        const data = await response.json();

        if (requestId !== latestRequestId) {
            return;
        }

        document.getElementById("supplyTemp").textContent =
            formatTemperature(data.supply);

        document.getElementById("returnTemp").textContent =
            formatTemperature(data.return);

        document.getElementById("coolingTemp").textContent =
            formatTemperature(data.delta_t);

        document.getElementById("roomTemp").textContent =
            formatTemperature(data.room);

        document.getElementById("outdoorTemp").textContent =
            formatTemperature(data.outdoor);

        document.getElementById("lastUpdated").textContent =
            "Last measurement: " + data.timestamp;
    } catch (error) {
        if (requestId !== latestRequestId) {
            return;
        }

        clearTemperatures();
        document.getElementById("lastUpdated").textContent =
            "Could not load measurement";

        console.error("API error:", error);
    }
}

// Load historical measurements from Flask API

let historyRequestId = 0;

async function loadTemperatureHistory(radiatorId, hours, showLoading = true) {
    const requestId = ++historyRequestId;

    const chartDescription =
        document.querySelector(".chart-section p");

    if (!temperatureChart) {
        chartDescription.textContent = "Chart unavailable - Chart.js could not load";
        return;
    }

    function clearChart() {
        temperatureChart.data.labels = [];
        temperatureChart.data.datasets.forEach(dataset => {
            dataset.data = [];
        });
        temperatureChart.update("none");
    }

    if (showLoading) {
        chartDescription.textContent = "Loading temperature history...";
        clearChart();
    }

    try {
        const response = await fetch(
            "/api/history?radiator_id=" +
            encodeURIComponent(radiatorId) +
            "&hours=" + hours,
            { cache: "no-store" }
        );

        if (!response.ok) {
            throw new Error("Could not load temperature history");
        }

        const data = await response.json();

        if (requestId !== historyRequestId) {
            return;
        }

        const readings = data.measurements;

        // Update timestamps

        temperatureChart.data.labels = readings.map(reading => {
            if (hours === 1) {
                return reading.timestamp.slice(11);
            }

            return reading.timestamp.slice(5, 16);
        });

        // Update temperature values

        temperatureChart.data.datasets[0].data =
            readings.map(reading => reading.supply);

        temperatureChart.data.datasets[1].data =
            readings.map(reading => reading.return);

        temperatureChart.update("none");
        chartDescription.textContent = readings.length
            ? "Historical radiator data"
            : "No measurements in this period";
    } catch (error) {
        if (requestId !== historyRequestId) {
            return;
        }

        clearChart();
        chartDescription.textContent =
            "Could not load temperature history";

        console.error("History API error:", error);
    }
}

// Load heating analysis from Flask API

let analysisRequestId = 0;

async function loadHeatingAnalysis(radiatorId, showLoading = true) {
    const requestId = ++analysisRequestId;

    const panel = document.getElementById("analysisPanel");
    const status = document.getElementById("analysisStatus");
    const title = document.getElementById("analysisTitle");
    const description = document.getElementById("analysisDescription");
    const note = document.querySelector(".analysis-note");

    // Clear the previous room's result, but avoid flashing during polling.
    if (showLoading) {
        panel.classList.remove("warning");
        panel.classList.add("unavailable");
        status.textContent = "Loading";
        title.textContent = "Loading analysis...";
        description.textContent = "";
        note.textContent = "";
    }

    try {
        const response = await fetch(
            "/api/analysis?radiator_id=" +
            encodeURIComponent(radiatorId),
            { cache: "no-store" }
        );

        if (!response.ok) {
            throw new Error("Could not load heating analysis");
        }

        const data = await response.json();

        if (requestId !== analysisRequestId) {
            return;
        }

        // Display the analysis result

        status.textContent = data.status;
        title.textContent = data.title;
        description.textContent = data.description;

        const detectorNames = {
            normal: "normal", low: "low", fault: "FAULT",
            not_running: "not heating", offline: "offline"
        };
        const detectorText = (data.detectors || [])
            .map(d => d.name + ": " + (detectorNames[d.state] || d.state))
            .join(" · ");

        // Update the colour of the analysis panel

        panel.classList.toggle("warning", data.anomaly === true);

        panel.classList.toggle(
            "unavailable",
            data.anomaly !== true && data.anomaly !== false
        );

        // Display information about the model

        if (data.mode === "demo") {
            note.textContent =
                "Simulated analysis - ML model not connected";
        } else if (!data.model_connected) {
            note.textContent = "ML model not connected";
        } else if (data.analysis_date) {
            note.textContent =
                "Live analysis " + data.analysis_date +
                (detectorText ? " — " + detectorText : "");
        } else {
            note.textContent = "Analysis date unavailable";
        }
    } catch (error) {
        if (requestId !== analysisRequestId) {
            return;
        }

        panel.classList.remove("warning");
        panel.classList.add("unavailable");

        status.textContent = "Unavailable";
        title.textContent = "Could not load analysis";
        description.textContent =
            "The heating analysis is currently unavailable.";

        note.textContent = "";

        console.error("Analysis API error:", error);
    }
}

function updateRoom() {
    const selectedRoom = rooms[roomSelect.value];

    document.getElementById("roomTitle").textContent =
        selectedRoom.name;

    // Reset temperature cards while loading

    clearTemperatures();

    document.getElementById("lastUpdated").textContent =
        "Loading measurement...";

    // Get latest temperatures from Flask

    loadLatestMeasurement(roomSelect.value);

    // Load historical temperatures from Flask
    loadTemperatureHistory(roomSelect.value, selectedPeriod);

    // Load heating analysis from Flask

    loadHeatingAnalysis(roomSelect.value);
}

// Listen for changes in the dropdown menu

roomSelect.addEventListener("change", updateRoom);

// Listen for changes in the time period

const timeButtons = document.querySelectorAll(".time-button");

timeButtons.forEach(button => {
    button.addEventListener("click", () => {
        selectedPeriod = Number(button.dataset.hours);

        timeButtons.forEach(btn => {
            btn.classList.remove("active");
        });

        button.classList.add("active");

        loadTemperatureHistory(roomSelect.value, selectedPeriod);
    });
});

// Hide rooms that have no measurements (in live mode only the radiators
// with a sensor are shown), then display the selected room.

async function initRooms() {
    try {
        const response = await fetch("/api/radiators", { cache: "no-store" });
        if (response.ok) {
            const available = (await response.json()).radiators;
            if (available.length) {
                [...roomSelect.options].forEach(option => {
                    if (!available.includes(option.value)) option.remove();
                });
                available.forEach(id => {
                    if (![...roomSelect.options].some(o => o.value === id)) {
                        rooms[id] = rooms[id] || { name: id };
                        roomSelect.add(new Option(rooms[id].name, id));
                    }
                });
            }
        }
    } catch (error) {
        console.error("Radiator list error:", error);
    }
    updateRoom();
}

initRooms();

// Report a problem

const problemForm = document.getElementById("problemForm");
const reportMessage = document.getElementById("reportMessage");
const reportList = document.getElementById("reportList");
const reportButton = problemForm.querySelector("button");

// Names of the different fault types

const faultNames = {
    radiator_covered: "Radiator covered",
    thermostat_blocked: "Blocked thermostat",
    thermostat_off: "Radiator turned off",
    thermostat_max: "Thermostat fully open",
    window_open: "Open window",
    other: "Other problem"
};

// Load saved reports from Flask

async function loadReports() {
    try {
        const response = await fetch("/api/reports", {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error("Could not load reports");
        }

        const data = await response.json();

        reportList.replaceChildren();

        data.reports.forEach(report => {
            const listItem = document.createElement("li");

            const roomName =
                rooms[report.radiator_id]?.name ||
                report.radiator_id;

            const faultName =
                faultNames[report.fault_type] ||
                report.fault_type;

            const timestamp =
                new Date(report.timestamp).toLocaleString("da-DK");

            listItem.textContent =
                roomName + " | " +
                faultName + " | " +
                timestamp + " | " +
                report.description;

            reportList.appendChild(listItem);
        });
    } catch (error) {
        reportList.textContent = "Could not load saved reports.";
        console.error("Reports API error:", error);
    }
}

// Submit a new fault report

problemForm.addEventListener("submit", async function(event) {
    event.preventDefault();

    const report = {
        radiator_id: roomSelect.value,
        fault_type: document.getElementById("faultType").value,
        description: document.getElementById("faultDescription").value
    };

    reportButton.disabled = true;

    reportMessage.textContent = "Saving report...";

    try {
        const response = await fetch("/api/reports", {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(report)
        });

        if (!response.ok) {
            throw new Error("Could not save report");
        }

        reportMessage.style.color = "#27845b";

        reportMessage.textContent =
            "Problem reported successfully.";

        problemForm.reset();

        await loadReports();
    } catch (error) {
        reportMessage.style.color = "#c0392b";

        reportMessage.textContent =
            "Could not save report. Please try again.";

        console.error("Report error:", error);
    } finally {
        reportButton.disabled = false;
    }
});

// Load existing reports when the website opens

loadReports();
// Load system status from Flask API

let statusRequestId = 0;

async function loadSystemStatus() {
    const requestId = ++statusRequestId;

    const status = document.getElementById("systemStatus");
    const description = document.getElementById("systemDescription");

    try {
        const response = await fetch("/api/status", {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error("Could not load system status");
        }

        const data = await response.json();
        if (requestId !== statusRequestId) return;

        document.getElementById("modeBadge").textContent =
            data.mode === "live" ? "Live" : "Demo mode";

        if (data.data_source === "supabase") {
            const age = data.last_reading_age_min;
            if (data.live_sensors) {
                status.textContent = "Live sensors";
                status.style.color = "#27845b";
                description.textContent =
                    "Last reading " + (age < 1 ? "less than a minute" : Math.round(age) + " min") + " ago";
            } else {
                status.textContent = "Sensor offline";
                status.style.color = "#c0392b";
                description.textContent = age === null
                    ? "No readings received"
                    : "No reading for " + Math.round(age) + " min";
            }
        } else if (data.data_source === "demo_csv") {
            status.textContent = "Demo data";
            status.style.color = "#174e43";

            description.textContent =
                "Using historical example data";
        } else if (data.data_source === "external_csv") {
            status.textContent = "External data";
            status.style.color = "#2980b9";

            description.textContent =
                "External CSV configured - live sensors not verified";
        } else {
            status.textContent = "Unknown data source";
            status.style.color = "#64748b";

            description.textContent =
                "Data source could not be identified";
        }
    } catch (error) {
        if (requestId !== statusRequestId) return;

        status.textContent = "Connection unavailable";
        status.style.color = "#c0392b";

        description.textContent =
            "Could not reach status API";

        console.error("System status error:", error);
    }
}

// Load system status when the website opens

loadSystemStatus();

// Refresh dashboard data every 30 seconds, without clearing the display first.
const REFRESH_INTERVAL = 30000;
let refreshInProgress = false;

async function refreshDashboard() {
    if (refreshInProgress) return;
    refreshInProgress = true;
    try {
        const radiatorId = roomSelect.value;
        await Promise.all([
            loadLatestMeasurement(radiatorId),
            loadTemperatureHistory(radiatorId, selectedPeriod, false),
            loadHeatingAnalysis(radiatorId, false),
            loadSystemStatus()
        ]);
    } finally {
        refreshInProgress = false;
    }
}

setInterval(refreshDashboard, REFRESH_INTERVAL);
