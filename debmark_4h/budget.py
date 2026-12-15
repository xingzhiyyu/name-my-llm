"""Time the whole invocation, including bootstrap, not just GPU training."""
import math,os,signal,subprocess,sys,time

class Budget:
    def __init__(self,deadline,s2steps,now=time.time):
        self.end=deadline
        self.now=now
        self.s2steps=s2steps
        self.val=60.
        self.write=60.
        self.rate=None
        self.stage_start=self.left()
    def left(self):
        return self.end-self.now()
    def observe(self,seconds):
        self.rate=seconds if self.rate is None else .75*self.rate+.25*seconds
    def reserve(self):
        # S2 has roughly half the effective batch size of S1. Keep a pessimistic margin.
        speed=self.rate if self.rate is not None else 2.
        target=self.s2steps*speed*.9+4*self.val+2*self.write+180
        return min(.55*self.stage_start,max(1800.,target))
    def wrapup(self):
        return max(300.,self.val*1.6+self.write*1.5+90.)
    def switch(self):
        return self.left()<=self.reserve()+self.wrapup()
    def pause(self):
        return self.left()<=self.wrapup()

def launch():
    started=time.time()
    minutes=float(os.environ.get('MINUTES','210'))
    if not math.isfinite(minutes) or minutes<1 or minutes>240:
        sys.exit('Set MINUTES between 1 and 240, leaving time for upload and download.')
    end=started+60*minutes
    env=dict(os.environ,DEBMARK_END=str(end),PYTHONUNBUFFERED='1')
    print(f'Wall budget {minutes:g} minutes (includes setup), stop by {time.strftime("%F %T %Z",time.localtime(end))}')
    child=subprocess.Popen(['bash','setup.sh',*sys.argv[1:]],env=env,start_new_session=True)
    try:
        return child.wait(timeout=max(0,end-time.time()-10))
    except (subprocess.TimeoutExpired,KeyboardInterrupt):
        print('Time limit or interrupt. Keeping last completed checkpoint.')
        try:
            os.killpg(child.pid,signal.SIGTERM)
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        return 124

if __name__=='__main__':sys.exit(launch())
