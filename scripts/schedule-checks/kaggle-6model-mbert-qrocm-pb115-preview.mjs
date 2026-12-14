import { execFileSync } from "node:child_process";

const slug = "xingzhiyu111/name-that-llm-six-model-modernbert-qrocm-pb115-mix";
const out = execFileSync(
  "/Users/xingzhiyu/Documents/name-llm/.venv/bin/kaggle",
  ["kernels", "status", slug],
  { encoding: "utf8", timeout: 25000 }
).trim();

console.log(out);
if (/COMPLETE|ERROR|CANCEL/i.test(out)) {
  console.log("CINDY_PRECHECK_OK");
  process.exit(0);
}
if (/RUNNING|QUEUED/i.test(out)) {
  console.log("CINDY_PRECHECK_OK");
  process.exit(2);
}
process.exit(1);
