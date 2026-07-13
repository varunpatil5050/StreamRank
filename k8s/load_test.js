// k6 open-loop load test (plan §10.4: coordinated-omission-aware).
//
// Uses constant-arrival-rate executors, NOT a fixed VU pool: requests are issued on a
// schedule regardless of how fast prior ones finished, so a latency spike shows up as a
// tail instead of being hidden behind back-pressure (the coordinated-omission trap that
// closed-loop VU tests fall into). Three arrival tiers; p99 from the open-loop run is the
// headline. Closed-loop per-stage numbers come from `make latency`.
//
//   k6 run -e BASE=http://localhost:8000 k8s/load_test.js
import http from "k6/http";
import { check } from "k6";

const BASE = __ENV.BASE || "http://localhost:8000";

export const options = {
  scenarios: {
    tier_50:  { executor: "constant-arrival-rate", rate: 50,  timeUnit: "1s",
                duration: "20s", preAllocatedVUs: 20, maxVUs: 100, startTime: "0s" },
    tier_150: { executor: "constant-arrival-rate", rate: 150, timeUnit: "1s",
                duration: "20s", preAllocatedVUs: 50, maxVUs: 300, startTime: "25s" },
    tier_300: { executor: "constant-arrival-rate", rate: 300, timeUnit: "1s",
                duration: "20s", preAllocatedVUs: 100, maxVUs: 600, startTime: "50s" },
  },
  thresholds: {
    http_req_failed: ["rate<0.01"],
    http_req_duration: ["p(99)<150"],   // the §8.1 hard-alert ceiling
  },
};

export default function () {
  const uid = Math.floor(Math.random() * 6000) + 1;
  const body = JSON.stringify({
    user_id: String(uid), k: 10,
    context: { session_id: "k6", ts: 1598900000 },
  });
  const res = http.post(`${BASE}/recommend`, body,
                        { headers: { "Content-Type": "application/json" } });
  check(res, { "status 200": (r) => r.status === 200 });
}
