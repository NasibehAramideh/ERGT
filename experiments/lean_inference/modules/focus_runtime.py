"""Opt-in, session-private CPU inference. No change outside a request context.

For one verified pure reduction of [1,n,d] x [1,n,d] into [1,n,n]:
  f = current()
  if f and f.lean:
      d = f.pairs("initial_d2", x, y,
           lambda a,b: (a.unsqueeze(2)-b.unsqueeze(1)).square().sum(-1))
  else:
      d = original_expression
Only pass an equation identical to the original formula. Both axes are fully
covered. No captured changing dependencies. Use rows() for a separate
pointwise operation, or tiled_rows() for other pair blocks without caching.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from .row_reuse import RowReuse, _check, _same, _meta, _nbytes, _copy
from .lean_ops import tiled_rows

_active = ContextVar('ergt_focus_session', default=None)
def current():
    return _active.get()


class Session:
    """Private to one frozen model, sequence and project. Budget = 8 MiB
    retained tensor payload, excluding output, workspace and Python overhead.
    Up to two pair sites (3 MiB each), one row site (2 MiB).
    """
    def __init__(self, mode, model, namespace):
        if mode not in ('reference','lean','reuse') or not namespace:
            raise ValueError('unknown mode or namespace')
        self.mode, self.model, self.namespace = mode, model, namespace
        self.lean, self.use = mode!='reference', mode=='reuse'
        self.busy=False
        self.clear()

    def clear(self):
        self.history={}
        self.row_cache=RowReuse(2*1024**2)
        self.count={}
        self.current_sites=set()

    @contextmanager
    def request(self):
        import torch
        if (self.busy or current() is not None or self.model.training
              or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled('cpu')):
            raise RuntimeError('requires isolated FP32 inference')
        self.count=dict(reused_blocks=0,recomputed_blocks=0,retained_bytes=0,
                        pair_hits=0,row_hits=0,pair_elems_reused=0,pair_elems=0,
                        frontier_steps=0,tile_calls=0,lean_returns=0)
        self.current_sites=set()
        self.busy=True
        token=_active.set(self)
        try:
            yield self
            self.history={s:v for s,v in self.history.items() if s in self.current_sites}
            if '_row' not in self.current_sites:
                self.row_cache.clear()
            self.count['retained_bytes']=sum(v[-1] for v in self.history.values())+self.row_cache.stats['retained_bytes']
            if self.count['retained_bytes'] > 8*1024**2:
                raise RuntimeError('cache accounting overflow')
        except BaseException:
            self.clear()
            raise
        finally:
            _active.reset(token)
            self.busy=False

    def _site(self,key):
        if not self.busy or not self.lean or key in self.current_sites:
            raise RuntimeError('one call per named site per candidate forward')
        self.current_sites.add(key)

    def rows(self,site,rows,compute,shared=(),block_rows=16,dim=1,output_dim=1):
        self._site('_row')
        result=self.row_cache.apply(namespace=self.namespace+'/'+site,rows=rows,shared=shared,
                      compute=compute,dim=dim,output_dim=output_dim,block_rows=block_rows,enabled=self.use)
        for k in ('reused_blocks','recomputed_blocks'):
            self.count[k]+=self.row_cache.stats[k]
        self.count['row_hits']+=self.row_cache.stats['reused_blocks']
        return result

    def pairs(self,site,left,right,compute,block=32):
        """Exact unchanged block reuse for one reduced pair field. compute(a,b)
        may use only a, b and fixed constants bound to this site. Keep any
        masks, reductions across pairs, softmax, top-k and graph work outside.
        If either operand segment changes, recompute that Cartesian tile.
        """
        import torch
        if not isinstance(site,str) or not site or site.startswith('_'):
            raise ValueError('need a unique stable site name')
        self._site(site)
        if len(self.current_sites-{'_row'})>2 or block<1:
            raise ValueError('two pair sites maximum')
        for x in (left,right):
            _check(torch,x)
            if x.dtype!=torch.float32 or x.ndim!=3 or x.shape[0]!=1:
                raise ValueError('expected [1,N,D] CPU FP32')
        n=left.shape[1]
        if right.shape[1]!=n or n<1:
            raise ValueError('different token axes')
        wanted=_nbytes(left)+_nbytes(right)+n*n*4
        cacheable=self.use and wanted<=3*1024**2
        key=(self.namespace,site,block,_meta(left),_meta(right),torch.get_num_threads())
        old=self.history.pop(site,None)
        if not cacheable or not old or old[0]!=key:
            old=None
        spans=[(i,min(i+block,n)) for i in range(0,n,block)]
        def matches(x,index):
            return [bool(old and _same(torch,x[:,i:j],old[index][:,i:j])) for i,j in spans]
        same_left,same_right=matches(left,1), matches(right,2)
        out=left.new_empty((1,n,n))
        for l,(i,j) in enumerate(spans):
            for r,(p,q) in enumerate(spans):
                dest=out[:,i:j,p:q]
                if same_left[l] and same_right[r]:
                    dest.copy_(old[3][:,i:j,p:q])
                    self.count['pair_hits']+=1
                    self.count['reused_blocks']+=1
                    self.count['pair_elems_reused']+=(j-i)*(q-p)
                else:
                    z=compute(left[:,i:j],right[:,p:q])
                    _check(torch,z)
                    if z.shape!=dest.shape or z.dtype!=torch.float32:
                        raise ValueError('pair expression returned a different layout')
                    dest.copy_(z)
                    del z
                    self.count['recomputed_blocks']+=1
                    self.count['tile_calls']+=1
        self.count['pair_elems']+=n*n
        del old
        if cacheable:
            # Never hold a view into the model output or hand the cached tensor to a consumer.
            self.history[site]=(key,_copy(torch,left),_copy(torch,right),_copy(torch,out),wanted)
        return out
