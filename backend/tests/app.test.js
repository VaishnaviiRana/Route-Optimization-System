const test = require("node:test");
const assert = require("node:assert/strict");
const app = require("../app");

test("GET /api/health returns success status", async () => {
    const server = app.listen(0);
    const { port } = server.address();
    try {
        const res = await fetch(`http://127.0.0.1:${port}/api/health`);
        assert.equal(res.status, 200);
        const body = await res.json();
        assert.equal(body.status, "success");
    } finally {
        server.close();
    }
});

test("POST /api/routes echoes source and destination", async () => {
    const server = app.listen(0);
    const { port } = server.address();
    try {
        const res = await fetch(`http://127.0.0.1:${port}/api/routes`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source: "Delhi", destination: "Noida" })
        });
        assert.equal(res.status, 200);
        const body = await res.json();
        assert.equal(body.status, "success");
        assert.equal(body.source, "Delhi");
        assert.equal(body.destination, "Noida");
    } finally {
        server.close();
    }
});
