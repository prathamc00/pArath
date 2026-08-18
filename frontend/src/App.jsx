import { useEffect, useState } from "react";
import { healthCheck } from "./services/api";

export default function App() {
  const [status, setStatus] = useState("checking...");

  useEffect(() => {
    healthCheck()
      .then((data) => setStatus(data.status || "unknown"))
      .catch(() => setStatus("unreachable"));
  }, []);

  return (
    <main>
      <h1>Deepfake Detector</h1>
      <p>Backend status: {status}</p>
    </main>
  );
}
