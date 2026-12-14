import { execFileSync } from "node:child_process";
import os from "node:os";
import path from "node:path";

const keyPath = path.join(os.homedir(), ".ssh", "radeon_cloud_ed25519");
const host = process.env.MBERT_SSH_HOST;
const port = process.env.MBERT_SSH_PORT || "22";
if (!host) {
  console.error("Set MBERT_SSH_HOST (e.g. root@<ip>) and optionally MBERT_SSH_PORT");
  process.exit(1);
}
const remoteCmd = [
  "RUN=/workspace/modernbert_large/runs/20261212_mbert_large_200k",
  'if [ -f "$RUN/stage2/last.txt" ]; then echo "STATUS=DONE"; tail -n 5 "$RUN/train.log" 2>/dev/null || true; exit 0; fi',
  'if pgrep -f "[t]rain_modernbert.py" >/dev/null; then echo "STATUS=RUNNING"; tail -n 3 "$RUN/train.log" 2>/dev/null || true; exit 0; fi',
  'echo "STATUS=STOPPED"; tail -n 10 "$RUN/train.log" 2>/dev/null || true'
].join("; ");

const out = execFileSync(
  "ssh",
  [
    "-i", keyPath,
    "-o", "IdentitiesOnly=yes",
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-p", port,
    host,
    remoteCmd,
  ],
  { encoding: "utf8", timeout: 25000 }
);

console.log(out.trim());
if (out.includes("STATUS=DONE") || out.includes("STATUS=STOPPED")) {
  console.log("CINDY_PRECHECK_OK");
  process.exit(0);
}
if (out.includes("STATUS=RUNNING")) {
  console.log("CINDY_PRECHECK_OK");
  process.exit(2);
}
process.exit(1);
