import {execFileSync} from 'node:child_process';
import {homedir} from 'node:os';
import {join} from 'node:path';
const cli=join(homedir(),'.local/bin/colab'),s='ntl-mark-l4';
const input=`from pathlib import Path
import json,time
def mark_status():
 p=Path('/content/train.log')
 d=Path('/content/marked_run')
 m=d/'metrics.jsonl'
 a=[json.loads(x) for x in m.read_text().splitlines()] if m.exists() else []
 log=p.read_text()
 flag=d/'reported_count'
 n=int(flag.read_text()) if flag.exists() else 3
 print('MARK',len(a),log.splitlines()[-1][:110], 'drive',Path('/content/drive/MyDrive').is_dir())
 if len(a)>max(n,3) or (d/'done.json').exists() or 'Traceback' in log or time.time()-p.stat().st_mtime>720:
  print('REPORT_MARK',[(r['name'],round(r['accuracy'],5)) for r in a])
  flag.write_text(str(len(a)))
mark_status()
`;
try{
 if(!execFileSync(cli,['status','-s',s],{encoding:'utf8',timeout:7000,stdio:'pipe'}).includes('gpu-l4-s-ase1b1-1bnkf3c24a4cp'))throw Error();
 const r=execFileSync(cli,['ssh','-s',s,'-i','/tmp/ntl_mark_key','--','python -'],{input,encoding:'utf8',timeout:18000,stdio:'pipe'});
 if(!r.includes('MARK '))throw Error();
 console.log(r.slice(-460));console.log('CINDY_PRECHECK_OK');process.exit(r.includes('REPORT_MARK')?0:2)
}catch{console.log('Check L4 connection');process.exit(0)}
