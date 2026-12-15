from pathlib import Path
import os,subprocess
root=Path('/content/nb3_wide')
assert (root/'base.log').exists()
os.chdir(root)
assert not Path('metrics.json').exists()
if Path('/content/drive/MyDrive').is_dir():
    backup=Path('/content/drive/MyDrive/name-llm/nb3-atlas-wide-200k-1215')
    backup.mkdir(parents=True,exist_ok=True)
    os.environ['ATLAS_BACKUP']=str(backup)
with open('train.log','a') as log:
    p=subprocess.Popen(['bash','run_a100.sh'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('started',p.pid,'backup',os.getenv('ATLAS_BACKUP','pending'))
