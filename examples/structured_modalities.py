"""Synthetic structured explanations: claims triage, inspection, network risk.

Nothing is trained on customer data. The toy functions have deliberately known
behavior so the perturbation effects can be checked. No model downloads.
"""
import argparse
import json
from pathlib import Path
import networkx as nx
import numpy as np
from openassureai import (
    OutputSpec, explain_text, explain_image, explain_graph, aggregate_structured,
    TorchVisionAdapter, TorchTextAdapter, TorchGraphAdapter, grad_cam,
    render_structured_html, structured_report_json,
)


def run(include_torch=False, output_dir="demo_reports"):
    results = []
    # Explicit tokenization, no protected special token can be altered.
    vocab = {"[MASK]": 0, "[CLS]": 1, "claim": 2, "duplicate": 3,
             "invoice": 4, "verified": 5, "[SEP]": 6}
    labels = ["[CLS]", "claim", "duplicate", "invoice", "verified", "[SEP]"]
    ids = [vocab[t] for t in labels]
    weights = np.array([0,0,.1,2.,.3,-1.4,0])
    def triage_logits(token_ids,attention_mask):
        logits = (weights[token_ids]*attention_mask).sum(axis=1)
        return np.column_stack((np.zeros_like(logits), logits))
    text_output = OutputSpec("logit",("routine","review"))
    def text_example(model, names=labels, token_ids=ids):
        return explain_text(model,token_ids,target="review",reference_token_id=vocab["[MASK]"],
                            labels=names,protected_positions=(0,len(token_ids)-1),outputs=text_output)
    text_result=text_example(triage_logits)
    results.append(text_result)
    other_labels=["[CLS]","claim","verified","[SEP]"]
    cohort=aggregate_structured([text_result,text_example(triage_logits,other_labels,[vocab[t] for t in other_labels])],
                               group_by=lambda c:c.label)

    # Artificial image (not a real damage photograph): nonzero pixel blocks
    # represent inspection signal; the toy model sums a central focus region.
    image=np.zeros((8,8,1),dtype=np.float32)
    image[2:4,2:4,0]=.9; image[4:6,4:6,0]=.5; image[:2,:2,0]=.2
    def inspection(x):
        return x[:,2:6,2:6].mean(axis=(1,2,3))[:,None]
    results.append(explain_image(inspection,image,target="inspection_score",patch_size=(2,2),
                                 outputs=OutputSpec("native",("inspection_score",))))

    # One-hop model: the entity receives incoming neighbor signals.
    graph=nx.DiGraph()
    graph.add_node("merchant-A",features=[.7])
    graph.add_node("account-B",features=[.1])
    graph.add_node("account-C",features=[.4])
    graph.add_edges_from([("merchant-A","account-B"),("account-C","account-B")])
    def network_score(g,node):
        value=g.nodes[node]["features"][0]+sum(g.nodes[n]["features"][0] for n in g.predecessors(node))
        return [[value]]
    results.append(explain_graph(network_score,graph,target="network_score",target_node="account-B",
                                 node_attribute="features",outputs=OutputSpec("native",("network_score",))))
    if include_torch:
        import torch
        from torch import nn

        class Sequence(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weights",torch.tensor(weights,dtype=torch.float32))
            def forward(self,input_ids,attention_mask):
                logits=(self.weights[input_ids]*attention_mask).sum(1)
                return torch.stack((torch.zeros_like(logits),logits),dim=1)

        class InspectionCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv=nn.Conv2d(1,1,1,bias=False)
                with torch.no_grad(): self.conv.weight.fill_(1)
            def forward(self,x):
                response=self.conv(x).mean((2,3))
                return torch.cat((torch.zeros_like(response),response),dim=1)

        class GraphMessagePassing(nn.Module):
            def forward(self,x,edge_index):
                src,dst=edge_index
                z=x.clone()
                z.index_add_(0,dst,x[src])
                return z

        results.append(text_example(TorchTextAdapter(Sequence())))
        adapter=TorchVisionAdapter(InspectionCNN())
        classes=OutputSpec("logit",("clear","review"))
        results.append(grad_cam(adapter,image,target="review",layer="conv",outputs=classes))
        results.append(explain_graph(TorchGraphAdapter(GraphMessagePassing(),scope="node"),
                                     graph,target_node="account-B",target="network_score",
                                     node_attribute="features",
                                     outputs=OutputSpec("native",("network_score",))))

    destination=Path(output_dir)
    destination.mkdir(parents=True,exist_ok=True)
    title="Synthetic claims, inspection and network explanations"
    report=structured_report_json(results,title=title)
    (destination/"structured_modalities.json").write_text(report,encoding="utf-8")
    (destination/"structured_modalities.html").write_text(render_structured_html(results,title=title),encoding="utf-8")
    (destination/"structured_text_cohort.json").write_text(json.dumps(cohort,indent=2,allow_nan=False),encoding="utf-8")
    print(f"Saved {len(results)} explanations and one cohort summary in {destination}")
    for r in results:
        d=r.to_dict()
        print(f'{d["modality"]:>5} | {d["method"]:<15} | {d["target"]}: {d["prediction"]:.6g}')
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch",action="store_true",help="Include PyTorch examples and Grad-CAM")
    parser.add_argument("--output-dir",default="demo_reports")
    args=parser.parse_args()
    run(args.torch,args.output_dir)
