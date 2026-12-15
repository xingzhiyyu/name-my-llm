import {spawnSync} from 'node:child_process';
const {GPUHOME_SSH_HOST: host, GPUHOME_SSH_PORT: port} = process.env;
if (!host || !port) { console.error('Set GPUHOME_SSH_HOST (user@host) and GPUHOME_SSH_PORT'); process.exit(1); }
const command = `cd /root/rivermind-data/wemm9 || exit 1
test -s state && test -s runner.pid || exit 1
state=$(cat state)
pid=$(cat runner.pid)
if ! ps -p "$pid" -o args= | grep -q '[b]ash run.sh'; then
  case "$state" in DONE|FAILED*) ;; *) state=DEAD;; esac
fi
echo "STATE=$state"
case "$state" in
  DOWNLOADING|RESUMING_DOWNLOAD) log=download.log
    wc -l download.parts
    du -h base/model.safetensors ;;
  TRAINING) log=train.log ;;
  CHECKING_INT8|EVALUATING) log=quant.log ;;
  PREPARING) log=prepare.log ;;
  *) log=runner.log ;;
esac
if [ -f "$log" ]; then
  echo "AGE=$(($(date +%s)-$(stat -c %Y "$log")))"
  tail -n 3 "$log" | cut -c1-240
else
  echo 'AGE=0'
fi
if [ -s run/step.txt ]; then echo "STEP=$(cat run/step.txt)"; fi
if [ -s run/metrics.jsonl ]; then tail -n 1 run/metrics.jsonl; fi
if [ -s run/quant.json ]; then echo HAVE_QUANT; fi
if [ -e run/start_reported ]; then echo START_REPORTED; fi
if [ -e run/first_reported ]; then echo FIRST_REPORTED; fi
if [ -e run/s1_reported ]; then echo S1_REPORTED; fi`;
const res=spawnSync('ssh',['-i',process.env.HOME+'/.ssh/cindy','-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=yes','-o','HostKeyAlgorithms=ssh-ed25519','-o','KnownHostsCommand=/bin/echo %H ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFiAiGdk4zaZxJQU0RPS+plsCblI2gW1LyCRQwBO1aI9','-p',port,host,command],{encoding:'utf8',timeout:22000});
if(res.status!==0){console.error(res.stderr||res.error||res.status);process.exit(1)}
const out=res.stdout.trim();
const state=out.match(/^STATE=(.+)$/m)?.[1], age=Number(out.match(/^AGE=(\d+)$/m)?.[1]);
if(!state||!Number.isFinite(age))process.exit(1);
const isTrain=state==='TRAINING';
const event=/^(DONE|FAILED|DEAD)/.test(state)||age>1000||
  (isTrain && /stage=1 step=|^STEP=/m.test(out) && !out.includes('START_REPORTED'))||
  (isTrain && /"name": "s1_/.test(out) && !out.includes('FIRST_REPORTED'))||
  (isTrain && /^STEP=2 /m.test(out) && !out.includes('S1_REPORTED'));
console.log(out);console.log('CINDY_PRECHECK_OK');process.exit(event?0:2);
