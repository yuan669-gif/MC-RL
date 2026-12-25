"""Bounded recovery for training-only MineRL mission startup failures."""
import socket

def reset_with_retry(env,task,seed,attempts=3):
    for attempt in range(1,attempts+1):
        try:return env.reset(task,seed)
        except (socket.timeout,ConnectionError,EOFError) as error:
            print('MISSION_START_RETRY',seed,attempt,type(error).__name__,str(error),flush=True)
            try:env.close()
            except Exception as close_error:print('MISSION_CLOSE_WARNING',type(close_error).__name__,flush=True)
            if attempt==attempts:raise
