"""Validation of original-source reuse and paired fusion contrasts."""
import unittest
from dataclasses import asdict,replace
from scripts.fusion_experiment import validate_document,summarize,COSTS,PRE_FUSION_ENGINE,OLD_FIELDS
from psique.params import make_params
from psique.experiments import engine_signature


def document(fusion=False,value=0.5):
    p=make_params(fusion=int(fusion))
    project=lambda d:d if fusion else {k:v for k,v in d.items() if k in OLD_FIELDS}
    conditions=[]
    for d,p0 in (("invade",0.1),("resist",0.9)):
        for c in ("on","off"):
            for k in ("superego","neutral"):
                q=replace(p,init_superego=p0,conservation=int(c=="on"),
                          superego_effects=int(k=="superego"))
                records=[dict(seed=s,final_share=value if k=="superego" else 0.25,
                              extinct=False,history=[]) for s in range(1000,1016)]
                conditions.append(dict(direction=d,conservation=c,kind=k,
                                       parameters=project(asdict(q)),runs=records))
    return p,dict(parameters=project(asdict(p)),
                  engine_sha256=engine_signature() if fusion else PRE_FUSION_ENGINE,
                  seed_values=list(range(1000,1016)),conditions=conditions)


class LegacyBridge(unittest.TestCase):
    def test_legacy_keeps_original_hashes(self):
        p,data=document(False)
        self.assertEqual(len(validate_document(data,p,legacy=True)),8)
        with self.assertRaises(ValueError): validate_document(data,p)

    def test_different_biology_is_not_a_legacy_reference(self):
        p,data=document(False)
        data["parameters"]["conceive"]=0
        with self.assertRaises(ValueError): validate_document(data,p,legacy=True)

    def test_new_source_requires_fusion_parameters(self):
        p,data=document(True)
        self.assertEqual(len(validate_document(data,p)),8)
        del data["parameters"]["fusion"]
        with self.assertRaises(ValueError): validate_document(data,p)

    def test_duplicate_seed_is_rejected(self):
        p,data=document(False)
        data["conditions"][0]["runs"][-1]["seed"]=1000
        with self.assertRaises(ValueError): validate_document(data,p,legacy=True)

    def test_fusion_effect_is_change_relative_to_neutral(self):
        _,off=document(False,value=0.5)
        _,on=document(True,value=0.75)
        summary=summarize({"core":{"both":{"off":off,"on":on}}})
        self.assertEqual(len(summary["changes"]),4)
        for row in summary["changes"]:
            self.assertEqual(row["change"]["mean"],0.25)
            self.assertEqual(row["change"]["se"],0)

    def test_cost_interaction_is_paired_difference_of_fusion_changes(self):
        _,off=document(False,value=0.5)
        _,on1=document(True,value=0.75)
        _,on2=document(True,value=1)
        summary=summarize({"core":{"both":{"off":off,"on":on1},
                                    "neither":{"off":off,"on":on2}}})
        for row in summary["cost_interactions"]:
            self.assertEqual(row["interaction"]["mean"],0.25)
            self.assertEqual(row["interaction"]["n_pairs"],16)
