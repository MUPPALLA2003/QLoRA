import torch
from contextlib import contextmanager

@contextmanager
def nvtx(name):
    
    if not torch.cuda.is_available():

        yield

        return

    torch.cuda.nvtx.range_push(name)

    try:

        yield

    finally:

        torch.cuda.nvtx.range_pop()


class NsightProfiler:
   

    def __init__(self,start_step=10,end_step=20,enabled=True):

        assert start_step >= 0
        assert end_step > start_step

        self.start_step = start_step
        self.end_step = end_step
        self.enabled = enabled and torch.cuda.is_available()
        self.started = False

    def step(self,i):

        if not self.enabled:

            return

        if i == self.start_step and not self.started:

            torch.cuda.cudart().cudaProfilerStart()
            self.started = True

        if i == self.end_step and self.started:

            torch.cuda.cudart().cudaProfilerStop()
            self.started = False

    def stop(self):
      
        if self.enabled and self.started:
            
            torch.cuda.cudart().cudaProfilerStop()
            self.started = False