from __future__ import annotations
import numpy as np
import pytest
from autorole.models.convex_activity import fit_convex,loss_gradient,predict_proba
from autorole.models.int8_linear import accumulate,dequantize_logits,quantize_head,quantize_input,write_c_header

def test_eleven_class_gradient_and_frozen_normalizer():
 rng=np.random.default_rng(4);x=rng.normal(size=(44,3));y=np.repeat(np.arange(11),4);m=fit_convex(x,y,n_classes=11,maxiter=3,maxfun=12)
 assert m['n_classes']==11 and m['theta'].shape==(4,11) and predict_proba(m,x[:2]).shape==(2,11) and m['gap_upper_bound']>=0
 theta=np.zeros((4,11));design=np.c_[x,np.ones(len(x))];weights=np.ones(11);loss,g=loss_gradient(theta,design,y,weights,.01,n_classes=11);eps=1e-6;plus=theta.copy();plus[0,7]=eps;minus=theta.copy();minus[0,7]=-eps
 assert np.isclose(g[0,7],(loss_gradient(plus,design,y,weights,.01,n_classes=11)[0]-loss_gradient(minus,design,y,weights,.01,n_classes=11)[0])/(2*eps),rtol=1e-4)

def test_multiclass_rejections_and_int8_shapes(tmp_path):
 x=np.arange(22,dtype=float).reshape(11,2);y=np.arange(11)
 with pytest.raises(ValueError):fit_convex(x,y,n_classes=12,maxiter=1,maxfun=1)
 with pytest.raises(ValueError):fit_convex(x,y,n_classes=1,maxiter=1,maxfun=1)
 theta=np.arange(44,dtype=float).reshape(4,11)/50;m=quantize_head(theta,n_classes=11);q=quantize_input(np.ones((2,3)));acc=accumulate(m,q)
 assert acc.shape==(2,11) and dequantize_logits(m,acc).shape==(2,11)
 write_c_header(m,tmp_path/'model.h');assert '#define MODEL_CLASSES 11' in (tmp_path/'model.h').read_text()
 with pytest.raises(ValueError):quantize_head(theta)
