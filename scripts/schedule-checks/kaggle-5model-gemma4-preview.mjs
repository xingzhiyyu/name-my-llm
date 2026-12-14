import { execFileSync } from "node:child_process";

const out = execFileSync(
  ".venv/bin/python",
  [
    "-c",
    [
      "from kaggle.api.kaggle_api_extended import KaggleApi",
      "api = KaggleApi(); api.authenticate()",
      "subs = api.competition_submissions('name-that-llm')",
      "hit = next((s for s in subs if str(s.ref) == '59757351'), None)",
      "assert hit is not None, 'Submission 59757351 not found'",
      "print(f'ref={hit.ref} status={hit.status} score={hit.public_score}')",
    ].join("; "),
  ],
  { encoding: "utf8", timeout: 30000 }
).trim();

console.log(out);
if (/COMPLETE|ERROR|FAILED|CANCEL/i.test(out)) {
  console.log("CINDY_PRECHECK_OK");
  process.exit(0);
}
if (/PENDING|QUEUED|RUNNING/i.test(out)) {
  console.log("CINDY_PRECHECK_OK");
  process.exit(2);
}
console.error("Unexpected submission status:", out);
process.exit(1);
