import { spawnSync } from "node:child_process";

const base = "/Users/xingzhiyu/Documents/name-llm";
const r = spawnSync(
  base + "/.venv/bin/python",
  ["kaggle_submission/super_pot_0737_plus_ours3_kernel/submit_super_pot.py"],
  { cwd: base, encoding: "utf8", timeout: 24000 }
);
if (![0, 1, 2].includes(r.status)) {
  console.error("Kaggle status check crashed:", r.stderr || r.stdout);
  process.exit(1);
}
if (r.stdout.trim()) console.log(r.stdout.trim());
console.log("CINDY_PRECHECK_OK");
process.exit(r.status === 2 ? 2 : 0);
