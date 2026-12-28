"""Validated intervention adapters for the RC6 explanation contracts.

Factories do not call the model. They independently reconstruct interventions
from the supplied explanation and input, then capture copies for audit replay.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import numpy as np

from .core import Attribution, frame, score
from .regression import RegressionAttribution, ForecastAdapter, predict_value
from .tables import align, category_columns, check_numbers, plain, set_column
from .structured import (StructuredExplanation, OutputSpec, ExplanationBudget,
                         _integer, _checked_scorer)
from .text import _tokens, _target
from .vision import _image
from .graph import _validate_graph, _key, _node_array
from .torch_structured import GradCAMResult, TorchVisionAdapter
from .ranking_assurance import RankingCase


def _validate(explanation,modality,method):
    if not isinstance(explanation,StructuredExplanation) or explanation.modality!=modality or explanation.method!=method:
        raise ValueError(f"Expected {modality}/{method} explanation")
    return {c.key:c for c in explanation.components}


def _selector(explanation,outputs):
    if outputs is None: outputs=OutputSpec(explanation.output_scale)
    if not isinstance(outputs,OutputSpec) or outputs.scale!=explanation.output_scale:
        raise ValueError("Output scale differs from original explanation")
    return _checked_scorer(outputs,explanation.target)


def _output_context(outputs):
    return {"output_names":None if outputs is None or outputs.names is None else list(outputs.names)}


def _case(e,components,callback,reference,context,admissible=None):
    kwargs={} if admissible is None else {"admissible":admissible}
    return RankingCase(e.modality,e.method,e.target,e.output_scale,e.prediction,
                       {k:c.delta for k,c in components.items()},callback,reference,
                       expected_singletons={k:c.perturbed_score for k,c in components.items()},
                       context=context,**kwargs)


def _callable(predict):
    if not callable(predict): raise TypeError("predict must be callable")


def text_ranking_case(explanation, predict, token_ids, *, attention_mask=None, outputs=None,
                      budget=ExplanationBudget()):
    """Reconstruct the exact recorded token/span interventions; no tokenizer downloads."""
    components=_validate(explanation,"text","token_occlusion")
    _callable(predict)
    ids=_tokens(token_ids)
    mask=np.ones(len(ids),dtype=np.int64) if attention_mask is None else np.asarray(attention_mask)
    if mask.shape!=ids.shape or mask.dtype.kind not in "biu" or not np.isin(mask,(0,1)).all():
        raise ValueError("Attention mask must be a matching binary vector")
    mask=np.array(mask,dtype=np.int64,copy=True)
    if explanation.metadata.get("sequence_length")!=len(ids) or explanation.metadata.get("active_tokens")!=int(mask.sum()):
        raise ValueError("Text input shape/mask does not match explanation")
    protected={_integer(i,"protected position",0,len(ids)-1) for i in explanation.metadata["protected_positions"]}
    policy=explanation.reference
    reference=_integer(policy["token_id"],"reference token ID",0,np.iinfo(np.int64).max)
    mask_attention=policy["mask_attention"]
    if type(mask_attention) is not bool: raise ValueError("Invalid mask policy")
    budget.check(len(components),ids.nbytes+mask.nbytes)
    spans={}; used=set()
    for key,c in components.items():
        if len(c.coordinates)!=2: raise ValueError("Invalid token span")
        start=_integer(c.coordinates[0],"span start",0,len(ids)-1)
        stop=_integer(c.coordinates[1],"span stop",start+1,len(ids))
        positions=set(range(start,stop))
        if key!=f"tokens:{start}:{stop}" or c.kind!=("token" if stop-start==1 else "span") or positions&used or positions&protected or not mask[start:stop].all():
            raise ValueError("Invalid, protected, padded or overlapping token span")
        spans[key]=(start,stop); used.update(positions)
    select=_selector(explanation,outputs)
    active=int(mask.sum())
    def admissible(removed):
        return removed<=spans.keys() and (not mask_attention or sum(spans[k][1]-spans[k][0] for k in removed)<active)
    def evaluate(removed):
        if not admissible(removed): raise ValueError("Inadmissible text intervention")
        altered=ids.copy(); attention=mask.copy()
        for key in removed:
            start,stop=spans[key]
            altered[start:stop]=reference
            if mask_attention: attention[start:stop]=0
        return float(select(predict(altered[None],attention[None]),1)[0])
    return _case(explanation,components,evaluate,{"token_id":reference,"mask_attention":mask_attention},
                 {"sequence_length":len(ids),"attention_mask":mask.tolist(),"protected_positions":sorted(protected),**_output_context(outputs)},admissible)


def _image_setup(image,layout,patch_size,reference,budget):
    x=_image(image,layout)
    h,w=x.shape[:2] if layout=="HWC" else x.shape[1:]
    ph,pw=patch_size
    ph=_integer(ph,"patch height",1,max(h,4096)); pw=_integer(pw,"patch width",1,max(w,4096))
    budget.check(((h+ph-1)//ph)*((w+pw-1)//pw),x.nbytes)
    raw=np.asarray(reference)
    if raw.dtype.kind not in "fiu" or raw.shape not in ((),x.shape):
        raise ValueError("Image reference must be scalar or image-shaped")
    with np.errstate(over="ignore",invalid="ignore"):
        ref=np.array(raw,dtype=np.float32,copy=True)
    if not np.isfinite(ref).all(): raise ValueError("Nonfinite image reference")
    policy=({"kind":"constant","value":float(ref)} if ref.ndim==0 else
            {"kind":"image","sha256_float32_c_order":hashlib.sha256(ref.tobytes()).hexdigest(),"shape":list(ref.shape)})
    boxes={f"patch:{y}:{z}":(y,min(y+ph,h),z,min(z+pw,w)) for y in range(0,h,ph) for z in range(0,w,pw)}
    context={"layout":layout,"image_shape":list(x.shape),"patch_size":[ph,pw]}
    def changed(removed):
        if not removed<=boxes.keys(): raise ValueError("Unknown image patch")
        altered=x.copy()
        for key in removed:
            y0,y1,x0,x1=boxes[key]
            index=(slice(y0,y1),slice(x0,x1),slice(None)) if layout=="HWC" else (slice(None),slice(y0,y1),slice(x0,x1))
            altered[index]=ref if ref.ndim==0 else ref[index]
        return altered[None]
    return boxes,policy,context,changed,h,w


def image_ranking_case(explanation,predict,image,*,reference=None,outputs=None,budget=ExplanationBudget()):
    """Use recorded patch geometry and verify the exact reference image hash."""
    components=_validate(explanation,"image","patch_occlusion")
    _callable(predict)
    if reference is None:
        if explanation.reference.get("kind")!="constant":
            raise ValueError("Supply the original image-shaped reference")
        reference=explanation.reference["value"]
    layout=explanation.metadata["layout"]
    boxes,policy,context,changed,h,w=_image_setup(image,layout,explanation.metadata["patch_size"],reference,budget)
    if (policy!=explanation.reference or context["image_shape"]!=explanation.metadata.get("image_shape")
        or h!=explanation.metadata.get("height") or w!=explanation.metadata.get("width")
        or set(boxes)!=set(components) or any(c.kind!="patch" or tuple(c.coordinates)!=boxes[k] for k,c in components.items())):
        raise ValueError("Image reference, shape or patch geometry mismatch")
    if isinstance(predict,TorchVisionAdapter) and predict.layout!=layout: raise ValueError("PyTorch image layout mismatch")
    select=_selector(explanation,outputs)
    return _case(explanation,components,lambda removed:float(select(predict(changed(removed)),1)[0]),policy,{**context,**_output_context(outputs)})


def gradcam_ranking_case(explanation,predict,image,*,patch_size=(16,16),reference=0.,
                         layout="HWC",outputs=None,budget=ExplanationBudget()):
    """Evaluate a positive CAM ranking against independently masked input patches.

    Native activation heatmap is projected using pixel-center nearest cells,
    then averaged within each input patch; this is not a receptive-field proof.
    """
    if not isinstance(explanation,GradCAMResult): raise TypeError("Expected GradCAMResult")
    _callable(predict)
    if isinstance(predict,TorchVisionAdapter) and predict.layout!=layout: raise ValueError("PyTorch image layout mismatch")
    boxes,policy,context,changed,h,w=_image_setup(image,layout,patch_size,reference,budget)
    cam=np.asarray(explanation.heatmap)
    if cam.ndim!=2 or not cam.size or cam.size>262144 or cam.dtype.kind not in "fiu" or not np.isfinite(cam).all() or np.any(cam<0) or np.any(cam>1):
        raise ValueError("Invalid normalized Grad-CAM map")
    if not np.isfinite(explanation.raw_max) or explanation.raw_max<0 or (explanation.raw_max==0 and np.any(cam)) or (explanation.raw_max>0 and not np.isclose(float(cam.max()),1.,atol=1e-6)):
        raise ValueError("Grad-CAM normalization/maximum mismatch")
    mh,mw=cam.shape
    ys=np.minimum(((np.arange(h)+.5)*mh/h).astype(int),mh-1)
    xs=np.minimum(((np.arange(w)+.5)*mw/w).astype(int),mw-1)
    weights={key:float(np.mean(cam[np.ix_(ys[y0:y1],xs[x0:x1])],dtype=np.float64)) for key,(y0,y1,x0,x1) in boxes.items()}
    select=_selector(explanation,outputs)
    return RankingCase("image","grad_cam",explanation.target,explanation.output_scale,explanation.prediction,
                       weights,lambda removed:float(select(predict(changed(removed)),1)[0]),policy,semantics="positive",
                       context={**context,"layer":explanation.layer,"native_heatmap_shape":[mh,mw],
                                "projection":"pixel_center_nearest_cell_patch_mean",**_output_context(outputs)})


def graph_ranking_case(explanation,predict,graph,*,outputs=None,budget=ExplanationBudget()):
    """Preserve target node and graph topology except for the recorded edge interventions."""
    components=_validate(explanation,"graph","graph_occlusion")
    _callable(predict); _validate_graph(graph); budget.check(len(components))
    metadata=explanation.metadata
    node=metadata.get("target_node")
    if (metadata.get("node_count")!=len(graph) or metadata.get("edge_count")!=graph.number_of_edges()
        or metadata.get("directed")!=graph.is_directed() or metadata.get("scope")!=("graph" if node is None else "node")
        or (node is not None and (type(node) not in (str,int) or node not in graph))):
        raise ValueError("Graph shape, direction or scope mismatch")
    attribute=explanation.reference["node_attribute"]
    ref=None if attribute is None else _node_array(explanation.reference["node_reference"])
    if attribute is None and explanation.reference["node_reference"] is not None:
        raise ValueError("Unexpected node reference")
    if attribute is not None and (not isinstance(attribute,str) or not attribute):
        raise ValueError("Invalid node attribute")
    edge_policy=explanation.reference["edges"]
    if edge_policy not in ("delete","unchanged"): raise ValueError("Invalid edge policy")
    ops={}
    for key,c in components.items():
        try:
            kind,encoded=key.split(":",1); ids=json.loads(encoded)
        except (ValueError,TypeError) as exc:
            raise ValueError("Invalid graph operation key") from exc
        if not isinstance(ids,list) or any(type(x) not in (str,int) for x in ids) or kind!=c.kind or c.coordinates:
            raise ValueError("Invalid graph component identity")
        if kind=="node" and len(ids)==1 and attribute is not None and ids[0] in graph and attribute in graph.nodes[ids[0]]:
            value=_node_array(graph.nodes[ids[0]][attribute])
            if ref.shape not in ((),value.shape) or key!=_key("node",ids[0]): raise ValueError("Invalid node reference or key")
            replacement=np.full(value.shape,float(ref)) if ref.ndim==0 else ref.copy()
            ops[key]=("node",ids[0],float(replacement) if replacement.ndim==0 else replacement)
        elif kind=="edge" and len(ids)==2 and edge_policy=="delete" and graph.has_edge(*ids):
            ordered=ids if graph.is_directed() else sorted(ids,key=lambda k:(type(k).__name__,k))
            if key!=_key("edge",*ordered): raise ValueError("Noncanonical edge key")
            ops[key]=("edge",*ids)
        else:
            raise ValueError("Graph intervention does not match graph/reference")
    original=deepcopy(graph)
    select=_selector(explanation,outputs)
    def evaluate(removed):
        if not removed<=ops.keys(): raise ValueError("Unknown graph operation")
        g=deepcopy(original)
        for key in sorted(removed):
            kind,a,b=ops[key]
            if kind=="node": g.nodes[a][attribute]=deepcopy(b)
            else: g.remove_edge(a,b)
        result=predict(g) if node is None else predict(g,node)
        return float(select(result,1)[0])
    context={"scope":metadata["scope"],"target_node":node,"directed":graph.is_directed(),
             "node_count":len(graph),"edge_count":graph.number_of_edges(),**_output_context(outputs)}
    return _case(explanation,components,evaluate,deepcopy(explanation.reference),context)


def tabular_ranking_case(explanation,adapter,observation,reference,*,budget=ExplanationBudget()):
    """Bridge prior classification, regression and fixed-horizon forecast APIs.

    The single intervention reference may differ from the SHAP background;
    no singleton equality is claimed for additive/surrogate methods.
    """
    if not isinstance(explanation,(Attribution,RegressionAttribution)): raise TypeError("Expected tabular attribution")
    names=list(explanation.values)
    if not names or any(not isinstance(n,str) or not n for n in names): raise ValueError("Use unique nonempty string column keys")
    x=frame(observation,names)
    if len(x)!=1 or not x.columns.is_unique or set(x.columns)!=set(names):
        raise ValueError("Tabular row/reference schema mismatch")
    names=list(x.columns)
    ref=frame(reference,names)
    if len(ref)!=1 or list(ref.columns)!=names:
        raise ValueError("Tabular row/reference schema mismatch")
    words=category_columns(x,ref)
    if words: ref,=align(x,ref)
    for row in (x,ref): check_numbers(row,words)
    budget.check(len(names),int(x.memory_usage(index=False,deep=True).sum()+ref.memory_usage(index=False,deep=True).sum())
                 if words else 16*len(names))
    # Copy independently, preserving the observed column dtypes.
    x=x.copy(deep=True); ref=ref.copy(deep=True)
    if isinstance(explanation,RegressionAttribution):
        target=_target(explanation.output); scale="native"
        modality="forecast" if isinstance(adapter,ForecastAdapter) else "regression"
        def predict(row): return float(predict_value(adapter,row,target)[0])
    else:
        target=_target(explanation.target); scale="probability"; modality="tabular"
        if isinstance(target,np.str_): target=str(target)
        def predict(row): return float(score(adapter,row,target)[0])
    def evaluate(removed):
        if not removed<=set(names): raise ValueError("Unknown tabular component")
        row=x.copy(deep=True)
        for name in removed:
            # Assignment as a column handles a floating reference for integer data.
            set_column(row,name,ref[name].iloc[0])
        return predict(row)
    # Record hash, not raw background/customer values. Numeric shape and order
    # included because feature identity is consequential to intervention policy.
    values=[ref[n].iloc[0] for n in names]
    values=[plain(v) for v in values]
    policy={"kind":"single_tabular_reference","sha256_ordered_values":hashlib.sha256(json.dumps(values,allow_nan=False,separators=(",",":")).encode()).hexdigest()}
    return RankingCase(modality,explanation.method,target,scale,explanation.prediction,explanation.values,evaluate,policy,
                       context={"feature_order":names,"dtypes":[str(t) for t in x.dtypes],"reference_dtypes":[str(t) for t in ref.dtypes]})
