import json
import csv
import io
import math
import os
from pathlib import Path
import zipfile
import tempfile
import subprocess
import unittest
from io import BytesIO
from uuid import uuid4
from unittest.mock import patch

from backend.app import create_app
from backend.circuit_studio import configurations, custom_preview, dataset_preview, preview
from backend.statevector import simulate_statevector
from backend.dataset_evaluation import evaluation_response
from backend.rf_v2_adapter import RAW_FIELDS, RFV2Adapter, RFV2Error, validate_rf_transaction

RF_INPUT = {
    "trans_date_trans_time": "2020-06-21T12:14:25", "cc_num": "2291163933867244",
    "merchant": "fraud_Kirlin and Sons", "category": "personal_care", "amt": "2.86",
    "gender": "M", "dob": "1968-03-19", "city_pop": "333497", "lat": "33.9659",
    "long": "-80.9355", "merch_lat": "33.986391", "merch_long": "-81.200714",
}


class StubRFV2:
    def __init__(self): self.calls=[]; self.resets=[]
    def status(self):
        return {"id":"rf_v2","name":"RF V2","status":"available","threshold":0.4462}
    def score(self, session, key, body):
        self.calls.append((session,key,body))
        return {"transaction_id":"rfv2_tx_demo","source":"rf_v2_model","prediction":"LEGIT",
                "risk_score":{"value":0.2,"scale_max":1.0},"threshold":0.4462}
    def reset(self, session): self.resets.append(session)
    def score_dataset(self, records):
        predictions=[]
        for row in records:
            if row.get("source_error"):
                continue
            predictions.append({"row_index":row["row_index"],"prediction":"FRAUD",
                "fraud_probability":0.8,"threshold":0.4462,"masked_identifier":"••••1234","inference_ms":1.0})
        return {"predictions":predictions,
            "rejected":[{"row_index":r["row_index"],"reason":r["source_error"]} for r in records if r.get("source_error")],
            "inference_duration_ms":float(len(predictions)),"threshold":0.4462,
            "model":"RandomForest V2 trained predict_proba scorer"}


class Stage12ModelAndCircuitTests(unittest.TestCase):
    def test_temporary_csv_registration_and_sample_circuits_use_the_same_backend_dataset(self):
        headers=["amount","merchant_category","cc_num","transaction_id"]
        rows=[
            ["10","food","4111111111111111","t-001"],
            ["50","travel","4111111111111111","t-002"],
            ["90","food","4111111111111111","t-003"],
            ["110","travel","4111111111111111","t-004"],
        ]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"transactions.csv"
            with path.open("w",newline="",encoding="utf-8") as f:
                writer=csv.writer(f);writer.writerow(headers);writer.writerows(rows)
            with path.open(newline="",encoding="utf-8") as f:
                parsed=list(csv.reader(f));csv_headers=parsed[0];csv_rows=parsed[1:]
            js="""const fs=require('fs'),vm=require('vm');const window={};vm.runInNewContext(fs.readFileSync('public/dataset-circuit.js','utf8'),{window});const {headers,rows}=JSON.parse(fs.readFileSync(0,'utf8'));const c=window.ObscuraDatasetCircuit.catalog(headers,rows,-1);const names=c.dimensions.map(x=>x.id);const fit=window.ObscuraDatasetCircuit.fit(headers,rows,names,-1);const samples=rows.map(r=>window.ObscuraDatasetCircuit.encode(fit,r).map(x=>x.angle));process.stdout.write(JSON.stringify({names,samples,excluded:c.excluded}));"""
            encoded=subprocess.run(["node","-e",js],input=json.dumps({"headers":csv_headers,"rows":csv_rows}),
                cwd=Path(__file__).resolve().parents[2],text=True,capture_output=True,check=True)
            circuit_data=json.loads(encoded.stdout)
        self.assertIn("cc_num",[x["name"] for x in circuit_data["excluded"]])
        self.assertIn("transaction_id",[x["name"] for x in circuit_data["excluded"]])
        self.assertFalse(any("fraud" in n.lower() or "label" in n.lower() for n in circuit_data["names"]))
        app=create_app(allowed_origins=set());owner=uuid4().hex
        status,registered,_=self.request(app,"/api/datasets/register",method="POST",
            body={"dataset_name":"transactions.csv","feature_names":circuit_data["names"],"samples":circuit_data["samples"]},
            headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,201)
        status,metadata,_=self.request(app,"/api/datasets/"+registered["dataset_ref"],headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,200);self.assertEqual(metadata["row_count"],4)
        self.assertEqual(metadata["feature_names"],circuit_data["names"])
        selected=["amount","merchant_category::category::0"]
        preview={"mode":"dataset","dataset_ref":registered["dataset_ref"],"sample_index":0,
                 "feature_names":selected,"qubits":2,"depth":1,"rotation_gate":"RY",
                 "rotation_qubits":[0,1],"entanglement":"none","entangler_gate":"CZ"}
        status,a,_=self.request(app,"/api/circuit-studio/preview",method="POST",body=preview,
            headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,200)
        self.assertEqual(set(preview),{"mode","dataset_ref","sample_index","feature_names","qubits","depth","rotation_gate","rotation_qubits","entanglement","entangler_gate"})
        expected_angles=[circuit_data["samples"][0][circuit_data["names"].index(n)] for n in selected]
        self.assertEqual(a["configuration"]["features"],expected_angles)
        self.assertEqual(a["gates"][0]["angle"],a["configuration"]["features"][0])
        single_feature=dict(preview,feature_names=["amount"],qubits=1,rotation_qubits=[0],
                            depth=2,rotation_gate="RZ")
        for entanglement in ("none","linear","ring"):
            status,single,_=self.request(app,"/api/circuit-studio/preview",method="POST",
                body=dict(single_feature,entanglement=entanglement),headers={"HTTP_X_OBSCURA_SESSION":owner})
            self.assertEqual(status,200)
            self.assertEqual(single["configuration"]["qubits"],1)
            self.assertEqual(single["configuration"]["features"],[circuit_data["samples"][0][circuit_data["names"].index("amount")]])
            self.assertEqual(single["configuration"]["gate_counts"],{"RZ":2})
            self.assertEqual([g["angle"] for g in single["gates"]],[single["configuration"]["features"][0]]*2)
            self.assertEqual(single["configuration"]["depth"],2)
        sample_b=dict(preview,sample_index=1)
        status,b,_=self.request(app,"/api/circuit-studio/preview",method="POST",body=sample_b,
            headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,200);self.assertNotEqual(a["configuration"]["features"],b["configuration"]["features"])
        different_feature=dict(preview,feature_names=["amount","merchant_category::category::1"])
        status,changed,_=self.request(app,"/api/circuit-studio/preview",method="POST",body=different_feature,
            headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,200);self.assertNotEqual(a["configuration"]["features"],changed["configuration"]["features"])
        newer_samples=[[x for x in row] for row in circuit_data["samples"]]
        newer_samples[0][circuit_data["names"].index("amount")]=math.pi
        status,new_dataset,_=self.request(app,"/api/datasets/register",method="POST",
            body={"dataset_name":"replacement.csv","feature_names":circuit_data["names"],"samples":newer_samples},
            headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,201);self.assertNotEqual(registered["dataset_ref"],new_dataset["dataset_ref"])
        second_owner_status=self.request(app,"/api/datasets/"+new_dataset["dataset_ref"],headers={"HTTP_X_OBSCURA_SESSION":uuid4().hex})[0]
        self.assertEqual(second_owner_status,403)

    def test_real_rf_v2_scores_a_temporary_csv_without_ground_truth_labels(self):
        archive=Path(os.environ.get("OBSCURA_RF_V2_ARCHIVE",Path.home()/"Downloads"/"OBSCURA_RF_V2.zip"))
        if not archive.is_file():self.skipTest("Verified RF V2 archive is not installed.")
        adapter=RFV2Adapter(archive)
        if adapter.status().get("status")!="available":self.skipTest("RF V2 archive is not loadable in this environment.")
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"fraud.csv"
            with path.open("w",newline="",encoding="utf-8") as f:
                writer=csv.DictWriter(f,fieldnames=RAW_FIELDS);writer.writeheader();writer.writerow(RF_INPUT)
            with path.open(newline="",encoding="utf-8") as f:source=next(csv.DictReader(f))
        owner=uuid4().hex;app=create_app(allowed_origins=set(),rf_v2_adapter=adapter)
        body={"records":[{"row_index":0,"features":source,"label":None}],
              "field_mapping":{name:name for name in RAW_FIELDS},"label_field":None}
        status,result,_=self.request(app,"/api/transactions/evaluate",method="POST",body=body,
            headers={"HTTP_X_OBSCURA_SESSION":owner,"HTTP_IDEMPOTENCY_KEY":"temporary-csv-real-inference-1"})
        self.assertEqual(status,200);self.assertEqual(result["source"],"rf_v2_model")
        self.assertEqual(result["valid_records"],1);self.assertEqual(result["rejected_records"],0)
        self.assertIsNone(result["metrics"]);self.assertEqual(result["predictions"][0]["row_index"],0)

    def test_rf_v2_dataset_predictions_and_label_metrics_use_the_saved_scorer(self):
        archive=Path(os.environ.get("OBSCURA_RF_V2_ARCHIVE",Path.home()/"Downloads"/"OBSCURA_RF_V2.zip"))
        if not archive.is_file():self.skipTest("Verified RF V2 archive is not installed.")
        adapter=RFV2Adapter(archive)
        if adapter.status().get("status")!="available":self.skipTest("RF V2 artifacts are not loadable in this test runtime.")
        records=[]
        for index,(timestamp,amount,label) in enumerate((("2020-06-21T12:14:25","2.86","0"),
                                                          ("2020-06-21T12:15:25","18.20","1"))):
            features=dict(RF_INPUT);features.update({"trans_date_trans_time":timestamp,"amt":amount})
            if index==1:features.update({"category":" PERSONAL_CARE ","gender":"m","city_pop":"333497.0"})
            records.append({"row_index":index,"features":features,"label":label})
        invalid=dict(RF_INPUT);invalid.update({"trans_date_trans_time":"2020-06-21T12:16:25","category":"unknown_category"})
        records.append({"row_index":2,"features":invalid,"label":"0"})
        app=create_app(allowed_origins=set(),rf_v2_adapter=adapter)
        body={"records":records,"field_mapping":{name:name for name in RAW_FIELDS},"label_field":"fraud_label"}
        status,result,_=self.request(app,"/api/transactions/evaluate",method="POST",body=body,
            headers={"HTTP_X_OBSCURA_SESSION":uuid4().hex,"HTTP_IDEMPOTENCY_KEY":"qsvc-flow-rf-eval-0001"})
        self.assertEqual(status,200);self.assertEqual(result["source"],"rf_v2_model")
        self.assertEqual(result["total_records"],3);self.assertEqual(result["valid_records"],2);self.assertEqual(result["rejected_records"],1)
        self.assertEqual(len(result["predictions"]),2);self.assertIsNotNone(result["metrics"])
        self.assertEqual(result["metrics"]["metric_rows"],2)
        self.assertEqual(result["rejected"][0]["row_index"],2)
        self.assertIn("category must match",result["rejected"][0]["reason"])
        self.assertTrue(all(x["prediction"] in {"FRAUD","LEGIT"} and 0<=x["fraud_probability"]<=1
                            for x in result["predictions"]))

    def test_saved_qsvc_api_is_post_only_and_accepts_engineered_features_without_labels(self):
        class StubQSVC:
            def __init__(self): self.calls=[]
            def infer(self,features):
                self.calls.append(features)
                from backend.circuit_studio import preview
                angles=[0.1,0.2,0.3,0.4]
                probabilities=[x["probability"] for x in preview("zz_full_r1",angles)["execution"]["probabilities"]]
                return {"source":"saved_qsvc_artifact","predictions":["LEGIT"],"decision_scores":[-0.5],
                        "threshold":0.982398460839172,"angles":[angles],"row_count":1,
                        "_aer_state_probabilities":probabilities}
        adapter=StubQSVC();app=create_app(allowed_origins=set(),qsvc_adapter=adapter);owner=uuid4().hex
        self.assertEqual(self.request(app,"/api/qsvc/predict")[0],405)
        status,body,_=self.request(app,"/api/qsvc/predict",method="POST",body={"features":[[1.0,0.0,0.0,0.0]]},
            headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,200);self.assertEqual(adapter.calls,[[[1.0,0.0,0.0,0.0]]])
        self.assertEqual(body["circuit_preview"]["configuration"]["id"],"zz_full_r1")
        self.assertEqual(body["circuit_preview"]["configuration"]["features"],body["angles"][0])
        self.assertTrue(body["circuit_preview"]["execution"]["available"])
        self.assertTrue(body["circuit_simulation_parity"]["verified"])
        self.assertLess(body["circuit_simulation_parity"]["max_probability_difference"],1e-10)
        status,body,_=self.request(app,"/api/qsvc/predict",method="POST",
            body={"features":[[1.0,0.0,0.0,0.0]],"labels":[0]},
            headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,400);self.assertIn("labels",body["error"]);self.assertEqual(len(adapter.calls),1)

    def test_frozen_saved_qsvc_scores_unseen_features_without_retraining(self):
        from backend.qsvc_adapter import QSVCAdapter
        python=Path(os.environ.get("OBSCURA_QSVC_PYTHON",Path(__file__).resolve().parents[2]/"obscura_quantum"/".venv"/"Scripts"/"python.exe"))
        model=Path(__file__).resolve().parents[2]/"obscura_quantum"/"artifacts"/"qsvc_aer.joblib"
        if not python.is_file() or not model.is_file():self.skipTest("Compatible isolated QSVC environment or frozen artifact is unavailable.")
        adapter=QSVCAdapter(python=str(python));app=create_app(qsvc_adapter=adapter);owner=uuid4().hex
        status,availability,_=self.request(app,"/api/qsvc/status")
        self.assertEqual(status,200);self.assertEqual(availability["status"],"available")
        status,result,_=self.request(app,"/api/qsvc/predict",method="POST",
            body={"features":[[1.5,0.0,0.0,0.0],[2.3,1.2,24.0,4.0]]},
            headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,200)
        self.assertEqual(result["source"],"saved_qsvc_artifact")
        self.assertEqual(result["row_count"],2)
        self.assertEqual(len(result["predictions"]),2)
        self.assertTrue(all(x in {"FRAUD","LEGIT"} for x in result["predictions"]))
        self.assertTrue(all(math.isfinite(x) for x in result["decision_scores"]))
        self.assertEqual(result["threshold"],0.982398460839172)
        self.assertTrue(all(len(x)==4 and all(0<=v<=math.pi for v in x) for x in result["angles"]))
        self.assertIn("not a calibrated probability",result["score_type"])
        self.assertTrue(result["circuit_simulation_parity"]["verified"])
        self.assertLess(result["circuit_simulation_parity"]["max_probability_difference"],1e-10)

    def test_dataset_metrics_match_known_binary_fixture(self):
        labels=[0,1,1,0];scores=[0.1,0.8,0.4,0.3]
        predictions=[{"row_index":i,"prediction":"FRAUD" if score>=0.5 else "LEGIT",
            "fraud_probability":score,"threshold":0.5,"masked_identifier":"••••1234","inference_ms":1.0}
            for i,score in enumerate(scores)]
        inference={"predictions":predictions,"rejected":[],"inference_duration_ms":4.0,
                   "threshold":0.5,"model":"test"}
        records=[{"row_index":i,"label":label} for i,label in enumerate(labels)]
        result=evaluation_response(inference,records,"is_fraud",5)
        metrics=result["metrics"]
        self.assertAlmostEqual(metrics["accuracy"],0.75)
        self.assertAlmostEqual(metrics["precision"],1.0)
        self.assertAlmostEqual(metrics["recall"],0.5)
        self.assertAlmostEqual(metrics["f1"],2/3)
        self.assertAlmostEqual(metrics["average_precision"],1.0)
        self.assertAlmostEqual(metrics["roc_auc"],1.0)
        self.assertEqual(metrics["confusion_matrix"],
            {"true_positive":1,"true_negative":2,"false_positive":0,"false_negative":1})
        one_class=evaluation_response(inference,[{"row_index":i,"label":0} for i in range(4)],
                                      "is_fraud",5)
        self.assertIsNone(one_class["metrics"]["roc_auc"])
        no_predictions=dict(inference,predictions=[])
        no_scored=evaluation_response(no_predictions,[{"row_index":0,"label":"1"}],"fraud_label",1)
        self.assertIsNone(no_scored["metrics"])
        self.assertIn("No rows were scored",no_scored["evaluation_note"])

    def test_exact_rf_v2_raw_contract_and_missing_field_rejection(self):
        txn=validate_rf_transaction(RF_INPUT)
        self.assertEqual(tuple(txn),RAW_FIELDS)
        self.assertEqual(txn["cc_num"],2291163933867244)
        self.assertEqual(txn["trans_date_trans_time"],"2020-06-21 12:14:25")
        missing=dict(RF_INPUT);missing.pop("merch_long")
        with self.assertRaisesRegex(RFV2Error,"merch_long"):
            validate_rf_transaction(missing)
        with self.assertRaisesRegex(RFV2Error,"digits-only"):
            validate_rf_transaction(dict(RF_INPUT,cc_num="demo-card-2048"))

    def test_verified_archive_runs_real_inference_with_isolated_card_history(self):
        archive=Path(os.environ.get("OBSCURA_RF_V2_ARCHIVE",Path.home()/"Downloads"/"OBSCURA_RF_V2.zip"))
        dataset=Path.home()/"Downloads"/"fraudTest.csv.zip"
        if not archive.is_file() or not dataset.is_file():
            self.skipTest("RF V2 archive or Sparkov sample data is not installed in Downloads.")
        adapter=RFV2Adapter(archive)
        status=adapter.status()
        if status["status"]!="available":
            self.skipTest(status["error"])
        groups={}
        with zipfile.ZipFile(dataset) as zipped:
            member=next(name for name in zipped.namelist() if name.lower().endswith(".csv"))
            with io.TextIOWrapper(zipped.open(member),encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    card=row["cc_num"]
                    groups.setdefault(card,[]).append(row)
                    if len(groups[card])==2:
                        break
        rows=sorted(next(items for items in groups.values() if len(items)==2),key=lambda x:x["trans_date_trans_time"])
        fields={name:rows[0][name] for name in RAW_FIELDS}
        next_fields={name:rows[1][name] for name in RAW_FIELDS}
        one,two=uuid4().hex,uuid4().hex;key=uuid4().hex
        first=adapter.score(one,key,fields)
        retry=adapter.score(one,key,fields)
        sequential=adapter.score(one,uuid4().hex,next_fields)
        isolated=adapter.score(two,uuid4().hex,next_fields)
        self.assertEqual(first["source"],"rf_v2_model")
        self.assertIn(first["prediction"],("FRAUD","LEGIT"))
        self.assertGreaterEqual(first["risk_score"]["value"],0)
        self.assertLessEqual(first["risk_score"]["value"],1)
        self.assertTrue(retry["idempotent_replay"])
        self.assertEqual(first["transaction_id"],retry["transaction_id"])
        self.assertEqual(sequential["source"],isolated["source"])
        self.assertEqual(adapter.sessions[two]["scorer"].state[int(rows[1]["cc_num"])]["n"],1)
        self.assertEqual(adapter.sessions[one]["scorer"].state[int(rows[1]["cc_num"])]["n"],2)
        app=create_app(rf_v2_adapter=adapter,allowed_origins=set())
        batch=[{"row_index":i,"features":{name:r[name] for name in RAW_FIELDS},"label":r["is_fraud"]}
               for i,r in enumerate(rows)]
        batch.append({"row_index":2,"features":{"amt":"bad"},"label":"1"})
        session_id=uuid4().hex;idem=uuid4().hex
        status,result,_=self.request(app,"/api/transactions/evaluate",method="POST",body={
            "records":batch,"field_mapping":{f:f for f in RAW_FIELDS},"label_field":"is_fraud"},
            headers={"HTTP_X_OBSCURA_SESSION":session_id,"HTTP_IDEMPOTENCY_KEY":idem})
        self.assertEqual(status,200);self.assertEqual(result["source"],"rf_v2_model")
        self.assertEqual(result["total_records"],3);self.assertEqual(result["valid_records"],2);self.assertEqual(result["rejected_records"],1)
        self.assertAlmostEqual(result["threshold"],0.446170882,places=9)
        self.assertTrue(all(0<=p["fraud_probability"]<=1 for p in result["predictions"]))
        self.assertTrue(all(p["prediction"]==("FRAUD" if p["fraud_probability"]>=p["threshold"] else "LEGIT")
                            for p in result["predictions"]))
        self.assertTrue(all(len(p["masked_identifier"])<=8 for p in result["predictions"]))
        self.assertNotIn(str(rows[0]["cc_num"]),json.dumps(result))
        self.assertIsNotNone(result["metrics"])
        retry_status,replayed,_=self.request(app,"/api/transactions/evaluate",method="POST",body={
            "records":batch,"field_mapping":{f:f for f in RAW_FIELDS},"label_field":"is_fraud"},
            headers={"HTTP_X_OBSCURA_SESSION":session_id,"HTTP_IDEMPOTENCY_KEY":idem})
        self.assertEqual(retry_status,200);self.assertTrue(replayed["idempotent_replay"])
        self.assertEqual([p["fraud_probability"] for p in result["predictions"]],
                         [p["fraud_probability"] for p in replayed["predictions"]])
        _,repeated,_=self.request(app,"/api/transactions/evaluate",method="POST",body={
            "records":batch,"field_mapping":{f:f for f in RAW_FIELDS},"label_field":"is_fraud"},
            headers={"HTTP_X_OBSCURA_SESSION":uuid4().hex,"HTTP_IDEMPOTENCY_KEY":uuid4().hex})
        self.assertEqual([p["fraud_probability"] for p in result["predictions"]],
                         [p["fraud_probability"] for p in repeated["predictions"]])

    def test_rf_validation_rejects_invalid_coordinates_and_unknown_fields(self):
        with self.assertRaisesRegex(RFV2Error,"lat"):
            validate_rf_transaction(dict(RF_INPUT,lat=91))
        with self.assertRaisesRegex(RFV2Error,"Unsupported"):
            validate_rf_transaction(dict(RF_INPUT,is_fraud=1))
        with self.assertRaisesRegex(RFV2Error,"training category"):
            validate_rf_transaction(dict(RF_INPUT,category="groceries"))

    def test_rf_validation_normalizes_csv_whitespace_case_and_integer_float_population(self):
        row=dict(RF_INPUT,cc_num=" 2291163933867244 ",category=" PERSONAL_CARE ",gender="m",
                 city_pop="333497.0",trans_date_trans_time=" 2020-06-21T12:14:25 ")
        normalized=validate_rf_transaction(row)
        self.assertEqual(normalized["cc_num"],2291163933867244)
        self.assertEqual(normalized["category"],"personal_care")
        self.assertEqual(normalized["gender"],"M")
        self.assertEqual(normalized["city_pop"],333497)
        self.assertEqual(normalized["trans_date_trans_time"],"2020-06-21 12:14:25")

    def test_rf_validation_namespaces_explicit_synthetic_card_tokens_only(self):
        first=validate_rf_transaction(dict(RF_INPUT,cc_num="SYNTH_CARD_0007"))
        repeated=validate_rf_transaction(dict(RF_INPUT,cc_num="synth_card_0007"))
        other=validate_rf_transaction(dict(RF_INPUT,cc_num="SYNTH_CARD_0008"))
        self.assertEqual(first["cc_num"],repeated["cc_num"])
        self.assertNotEqual(first["cc_num"],other["cc_num"])
        self.assertEqual(len(str(first["cc_num"])),20)
        with self.assertRaisesRegex(RFV2Error,"SYNTH_CARD_"):
            validate_rf_transaction(dict(RF_INPUT,cc_num="demo-card-2048"))

    def test_rf_adapter_status_fails_honestly_when_archive_is_absent(self):
        status=RFV2Adapter(archive_path="missing-rf-model.zip").status()
        self.assertEqual(status["status"],"unavailable")
        self.assertIn("OBSCURA_RF_V2_ARCHIVE",status["error"])
        self.assertEqual(status["required_fields"],list(RAW_FIELDS))

    def test_model_routes_report_status_and_send_rf_to_the_model_only(self):
        class StubQSVCStatus:
            def status(self):return {"status":"available","model":"Saved Phase 2.5 QSVC","classes":[0,1],"threshold":0.982398460839172}
        rf=StubRFV2();app=create_app(rf_v2_adapter=rf,qsvc_adapter=StubQSVCStatus(),allowed_origins=set())
        sid=uuid4().hex;key=uuid4().hex
        status,models,_=self.request(app,"/api/transactions/models")
        self.assertEqual(status,200)
        self.assertEqual(next(x for x in models["models"] if x["id"]=="rf_v2")["status"],"available")
        qsvc=next(x for x in models["models"] if x["id"]=="qsvc_research")
        self.assertEqual(qsvc["status"],"available");self.assertTrue(qsvc["inference_available"])
        self.assertEqual(qsvc["threshold"],0.982398460839172)
        status,result,_=self.request(app,"/api/transactions/rf-v2",method="POST",body=RF_INPUT,
                                     headers={"HTTP_X_OBSCURA_SESSION":sid,"HTTP_IDEMPOTENCY_KEY":key})
        self.assertEqual(status,200);self.assertEqual(result["source"],"rf_v2_model")
        self.assertEqual(rf.calls[0],(sid,key,RF_INPUT))
        self.assertEqual(self.request(app,"/api/transactions/rf-v2",method="GET")[0],405)
        self.assertEqual(self.request(app,"/api/transactions/models",method="POST")[0],405)
        self.request(app,"/api/transactions/reset",method="POST",headers={"HTTP_X_OBSCURA_SESSION":sid})
        self.assertEqual(rf.resets,[sid])

    def test_rf_only_model_status_does_not_start_the_saved_qsvc_worker(self):
        class ExpensiveQSVCStatus:
            calls=0
            def status(self):
                self.calls+=1
                raise AssertionError("RF-only status must not launch the QSVC runtime")
        qsvc=ExpensiveQSVCStatus()
        app=create_app(rf_v2_adapter=StubRFV2(),qsvc_adapter=qsvc,allowed_origins=set())
        status,models,_=self.request(app,"/api/transactions/models",query="include_qsvc=false")
        self.assertEqual(status,200)
        self.assertEqual({x["id"] for x in models["models"]},{"educational_simulation","rf_v2"})
        self.assertEqual(qsvc.calls,0)

    def test_dataset_evaluation_metrics_prediction_only_and_idempotent_retry(self):
        rf=StubRFV2();app=create_app(rf_v2_adapter=rf,allowed_origins=set())
        records=[
            {"row_index":0,"features":dict(RF_INPUT),"label":"1"},
            {"row_index":1,"features":dict(RF_INPUT),"label":"0"},
        ]
        headers={"HTTP_X_OBSCURA_SESSION":uuid4().hex,"HTTP_IDEMPOTENCY_KEY":uuid4().hex}
        self.assertEqual(self.request(app,"/api/transactions/evaluate",method="POST",
            body={"records":records,"field_mapping":dict({f:f for f in RAW_FIELDS},amt="is_fraud"),
                  "label_field":"is_fraud"},headers=headers)[0],400)
        status,result,_=self.request(app,"/api/transactions/evaluate",method="POST",
            body={"records":records,"field_mapping":{f:f for f in RAW_FIELDS},"label_field":"is_fraud"},headers=headers)
        self.assertEqual(status,200);self.assertEqual(result["valid_records"],2)
        self.assertEqual(result["predicted_fraud"],2);self.assertEqual(result["metrics"]["confusion_matrix"],
            {"true_positive":1,"true_negative":0,"false_positive":1,"false_negative":0})
        self.assertAlmostEqual(result["metrics"]["average_precision"],0.5)
        retry_status,retry,_=self.request(app,"/api/transactions/evaluate",method="POST",
            body={"records":records,"field_mapping":{f:f for f in RAW_FIELDS},"label_field":"is_fraud"},headers=headers)
        self.assertEqual(retry_status,200);self.assertTrue(retry["idempotent_replay"])
        conflict_headers=dict(headers,HTTP_IDEMPOTENCY_KEY=uuid4().hex)
        self.request(app,"/api/transactions/evaluate",method="POST",
            body={"records":records,"field_mapping":{f:f for f in RAW_FIELDS},"label_field":"is_fraud"},headers=conflict_headers)
        status,_,_=self.request(app,"/api/transactions/evaluate",method="POST",
            body={"records":records,"field_mapping":{f:f for f in RAW_FIELDS},"label_field":None},headers=conflict_headers)
        self.assertEqual(status,409)
        no_labels=[dict(row,label=None) for row in records]
        status,prediction_only,_=self.request(app,"/api/transactions/evaluate",method="POST",
            body={"records":no_labels,"field_mapping":{f:f for f in RAW_FIELDS},"label_field":None},
            headers={"HTTP_X_OBSCURA_SESSION":uuid4().hex,"HTTP_IDEMPOTENCY_KEY":uuid4().hex})
        self.assertEqual(status,200);self.assertIsNone(prediction_only["metrics"])
        self.assertEqual(prediction_only["predicted_fraud"],2)
        self.assertIn("absent",prediction_only["evaluation_note"])

    def test_verified_circuit_templates_match_archived_builder_metadata(self):
        self.assertEqual(len(configurations()),5)
        self.assertEqual({x["id"]:(x["qubits"],x["depth"],x["reps"]) for x in configurations()},
                         {"ry_rz_ring":(4,6,1),"reupload_2":(4,12,2),
                          "zz_full_r1":(4,17,1),"zz_linear_r1":(4,11,1),"zz_full_r2":(4,34,2)})
        full=preview("zz_full_r1")
        self.assertEqual(full["configuration"]["depth"],17)
        self.assertEqual(full["configuration"]["gate_counts"],{"H":4,"BARRIER":1,"P":10,"CX":12})
        linear=preview("zz_linear_r1")
        self.assertEqual(linear["configuration"]["gate_counts"],{"H":4,"BARRIER":1,"P":7,"CX":6})
        ring=preview("ry_rz_ring",[0.1,0.2,0.3,0.4])
        self.assertEqual(ring["configuration"]["gate_counts"],{"RY":4,"RZ":4,"CZ":4})
        self.assertTrue(ring["execution"]["available"])
        self.assertIn("not a trained model",ring["research_warning"])
        for item in ring["execution"]["probabilities"]:
            self.assertGreaterEqual(item["probability"],0)
        self.assertAlmostEqual(ring["execution"]["normalization"],1.0,places=12)
        with self.assertRaises(ValueError): preview("unknown_map")
        with self.assertRaises(ValueError): preview("ry_rz_ring",[0,1,2])
        with self.assertRaises(ValueError): preview("ry_rz_ring",[0,1,2,4])

    def test_custom_circuits_support_bounded_variable_qubit_counts(self):
        for qubits in (2,3,4,6,8):
            spec={"mode":"custom","qubits":qubits,"depth":2,"rotation_gate":"RY",
                  "rotation_qubits":list(range(qubits)),"entanglement":"linear",
                  "entangler_gate":"CZ","angles":[0.2]*qubits}
            result=custom_preview(spec);config=result["configuration"]
            self.assertEqual(config["qubits"],qubits)
            self.assertEqual(config["logical_layers"],2)
            self.assertEqual(config["gate_counts"],{"RY":2*qubits,"CZ":2*(qubits-1)})
            self.assertEqual(config["gate_count"],len(result["gates"]))
            self.assertTrue(all(0<=q<qubits for gate in result["gates"] for q in gate["qubits"]))
            self.assertTrue(result["execution"]["available"])
            self.assertAlmostEqual(result["execution"]["normalization"],1.0,places=12)
            self.assertIn("not a frozen research result",config["provenance"])
            check=config["qiskit_validation"]
            if check["available"]:
                self.assertTrue(check["constructed"])
                self.assertEqual(check["num_qubits"],qubits)
                self.assertEqual(check["gate_count"],len(result["gates"]))
                self.assertEqual(check["depth"],config["depth"])

    def test_custom_entanglement_gate_placement_and_determinism(self):
        base={"mode":"custom","qubits":3,"depth":1,"rotation_gate":"RX",
              "rotation_qubits":[0,2],"entanglement":"ring","entangler_gate":"CX",
              "angles":[0.1,0.2,0.3]}
        result=custom_preview(base);config=result["configuration"]
        self.assertEqual(result,custom_preview(base))
        self.assertEqual(config["gate_counts"],{"RX":2,"CX":3})
        rotations=[g for g in result["gates"] if g["gate"]=="RX"]
        self.assertEqual([g["qubits"][0] for g in rotations],[0,2])
        self.assertEqual(custom_preview(dict(base,entanglement="none"))["configuration"]["gate_counts"],{"RX":2})
        self.assertEqual(custom_preview(dict(base,entanglement="linear"))["configuration"]["gate_counts"],{"RX":2,"CX":2})
        self.assertTrue(custom_preview(dict(base,entanglement="none"))["execution"]["available"])

    def test_cpu_statevector_executes_gates_and_returns_exact_probabilities(self):
        bell=simulate_statevector([
            {"gate":"H","qubits":[0]},
            {"gate":"CX","qubits":[0,1]},
        ],2)
        probs={x["state"]:x["probability"] for x in bell["probabilities"]}
        self.assertAlmostEqual(probs["00"],0.5,places=12)
        self.assertAlmostEqual(probs["11"],0.5,places=12)
        self.assertAlmostEqual(probs["01"],0.0,places=12)
        self.assertAlmostEqual(probs["10"],0.0,places=12)
        self.assertEqual(bell["backend"],"ideal_cpu_statevector")
        self.assertAlmostEqual(bell["normalization"],1.0,places=12)
        flip=simulate_statevector([{"gate":"RY","qubits":[0],"angle":math.pi}],1)
        flip_probs={x["state"]:x["probability"] for x in flip["probabilities"]}
        self.assertAlmostEqual(flip_probs["1"],1.0,places=12)
        with self.assertRaisesRegex(ValueError,"one through eight"):
            simulate_statevector([],9)

    def test_custom_circuit_validation_rejects_bad_configuration(self):
        valid={"mode":"custom","qubits":4,"depth":2,"rotation_gate":"RY",
               "rotation_qubits":[0,1,2,3],"entanglement":"linear","entangler_gate":"CZ",
               "angles":[0.1,0.2,0.3,0.4]}
        invalid=[
            ("qubits",1),("qubits",9),("qubits",True),("depth",0),("depth",7),
            ("depth",2.5),("rotation_gate","H"),("rotation_gate",[]),
            ("rotation_qubits",[4]),("rotation_qubits",[1,1]),("rotation_qubits",[]),
            ("angles",[0,0,0]),("angles",[0,0,0,7]),("angles",[0,0,0,float("nan")]),
            ("angles",[0,0,0,True]),("entanglement","full"),("entanglement",[]),
            ("entangler_gate","SWAP"),("entangler_gate",[]),
        ]
        for key,value in invalid:
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                custom_preview(dict(valid,**{key:value}))
        with self.assertRaisesRegex(ValueError,"exactly the supported"):
            custom_preview(dict(valid,extra="not allowed"))

    def test_dataset_preview_preserves_dataset_angles_and_checks_feature_allowlist(self):
        payload={"mode":"dataset","dataset_id":"opaque","sample_index":3,
                 "features":[0.25,2.5],"feature_names":["amount","merchant_type"],
                 "qubits":2,"depth":2,"rotation_gate":"RY","rotation_qubits":[0,1],
                 "entanglement":"linear","entangler_gate":"CZ"}
        result=dataset_preview(payload,{"amount","merchant_type"})
        self.assertEqual(result["configuration"]["features"],[0.25,2.5])
        self.assertEqual(result["configuration"]["feature_names"],payload["feature_names"])
        self.assertEqual(result["configuration"]["sample_index"],3)
        self.assertEqual(result["gates"][0]["feature_name"],"amount")
        self.assertTrue(result["execution"]["available"])
        self.assertIn("not a validated research result",result["configuration"]["provenance"])
        with self.assertRaisesRegex(ValueError,"not allowed"):
            dataset_preview(dict(payload,feature_names=["amount","cc_num"]),{"amount","merchant_type"})

    def test_dataset_preview_api_binds_session_to_owner_and_does_not_change_presets(self):
        app=create_app(allowed_origins=set());owner=uuid4().hex
        body={"dataset_name":"fixture.csv","feature_names":["amount","merchant::category::0"],
              "samples":[[0.1,0.0],[2.9,math.pi],[1.4,0.0]]}
        status,session,_=self.request(app,"/api/datasets/register",method="POST",
            body=body,headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,201)
        self.assertEqual(session["row_count"],3);self.assertEqual(session["feature_count"],2)
        status,metadata,_=self.request(app,"/api/datasets/"+session["dataset_ref"],headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,200);self.assertEqual(metadata["dataset_name"],"fixture.csv")
        preview_body={"mode":"dataset","dataset_ref":session["dataset_ref"],"sample_index":0,
              "feature_names":["amount","merchant::category::0"],
              "qubits":2,"depth":1,"rotation_gate":"RX","rotation_qubits":[0,1],
              "entanglement":"none","entangler_gate":"CZ"}
        status,result,_=self.request(app,"/api/circuit-studio/preview",method="POST",body=preview_body,
                                     headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,200);self.assertEqual(result["configuration"]["features"],[0.1,0.0])
        self.assertEqual(result["configuration"]["gate_counts"],{"RX":2})
        second_body=dict(preview_body,sample_index=1)
        status,second,_=self.request(app,"/api/circuit-studio/preview",method="POST",body=second_body,
                                     headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,200);self.assertNotEqual(result["gates"][0]["angle"],second["gates"][0]["angle"])
        self.assertEqual(second["configuration"]["features"],[2.9,math.pi])
        self.assertEqual(second["configuration"]["sample_index"],1)
        self.assertEqual(self.request(app,"/api/datasets/"+session["dataset_ref"],headers={"HTTP_X_OBSCURA_SESSION":uuid4().hex})[0],403)
        self.assertEqual(self.request(app,"/api/circuit-studio/preview",method="POST",body=preview_body,
             headers={"HTTP_X_OBSCURA_SESSION":uuid4().hex})[0],403)
        self.assertEqual(self.request(app,"/api/circuit-studio/preview",method="POST",
             body=dict(preview_body,dataset_ref="expired"),headers={"HTTP_X_OBSCURA_SESSION":owner})[0],410)
        self.assertEqual(self.request(app,"/api/circuit-studio/preview",method="POST",
             body=dict(preview_body,sample_index=5),headers={"HTTP_X_OBSCURA_SESSION":owner})[0],400)
        self.assertEqual(self.request(app,"/api/circuit-studio/preview",method="POST",
             body=dict(preview_body,feature_names=["amount","cc_num"]),headers={"HTTP_X_OBSCURA_SESSION":owner})[0],400)
        self.assertEqual(self.request(app,"/api/datasets/register",method="POST",
             body=dict(body,raw_rows=[{"cc_num":"4111111111111111"}]),headers={"HTTP_X_OBSCURA_SESSION":owner})[0],400)
        self.assertEqual(len(configurations()),5)

    def test_dataset_circuit_session_expiry_is_enforced(self):
        app=create_app(allowed_origins=set());owner=uuid4().hex
        with patch("backend.app.time.monotonic",return_value=100):
            status,session,_=self.request(app,"/api/datasets/register",method="POST",
                body={"dataset_name":"temp.csv","feature_names":["amount","count"],"samples":[[0.1,0.2],[0.3,0.4]]},headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,201)
        body={"mode":"dataset","dataset_ref":session["dataset_ref"],"sample_index":0,
              "feature_names":["amount","count"],"qubits":2,
              "depth":1,"rotation_gate":"RY","rotation_qubits":[0,1],
              "entanglement":"none","entangler_gate":"CZ"}
        with patch("backend.app.time.monotonic",return_value=1901):
            status,expired,_=self.request(app,"/api/circuit-studio/preview",method="POST",body=body,
                headers={"HTTP_X_OBSCURA_SESSION":owner})
        self.assertEqual(status,410);self.assertIn("expired",expired["error"])

    def test_custom_circuit_api_is_separate_from_verified_presets_and_research(self):
        app=create_app(allowed_origins=set())
        spec={"mode":"custom","qubits":6,"depth":3,"rotation_gate":"RZ",
              "rotation_qubits":[0,2,4],"entanglement":"ring","entangler_gate":"CZ",
              "angles":[0.1,0.2,0.3,0.4,0.5,0.6]}
        status,result,_=self.request(app,"/api/circuit-studio/preview",method="POST",body=spec)
        self.assertEqual(status,200);self.assertEqual(result["configuration"]["qubits"],6)
        self.assertEqual(result["configuration"]["rotation_qubits"],[0,2,4])
        self.assertTrue(result["execution"]["available"])
        status,bad,_=self.request(app,"/api/circuit-studio/preview",method="POST",body=dict(spec,qubits=9))
        self.assertEqual(status,400);self.assertIn("2 through 8",bad["error"])
        status,presets,_=self.request(app,"/api/circuit-studio/configurations")
        self.assertEqual(status,200);self.assertEqual([x["id"] for x in presets["configurations"]],
            ["ry_rz_ring","reupload_2","zz_full_r1","zz_linear_r1","zz_full_r2"])
        self.assertTrue(all(x["qubits"]==4 for x in presets["configurations"]))
        status,overview,_=self.request(app,"/api/quantum/overview")
        self.assertEqual(status,200);self.assertEqual(overview["experiment_count"],94)

    def test_circuit_studio_api_is_separate_and_does_not_change_quantum_overview(self):
        app=create_app(allowed_origins=set())
        status,data,_=self.request(app,"/api/circuit-studio/configurations")
        self.assertEqual(status,200);self.assertEqual(len(data["configurations"]),5)
        status,diagram,_=self.request(app,"/api/circuit-studio/preview",method="POST",
                                     body={"feature_map":"reupload_2","features":[0.1,0.2,0.3,0.4]})
        self.assertEqual(status,200);self.assertEqual(diagram["configuration"]["gate_counts"],{"RY":8,"RZ":8,"CX":8})
        self.assertEqual(self.request(app,"/api/circuit-studio/preview",method="GET")[0],405)
        status,overview,_=self.request(app,"/api/quantum/overview")
        self.assertEqual(status,200);self.assertEqual(overview["experiment_count"],94)

    @staticmethod
    def request(app,path,*,method="GET",body=None,headers=None,query=""):
        raw=b"" if body is None else json.dumps(body).encode()
        env={"REQUEST_METHOD":method,"PATH_INFO":path,"QUERY_STRING":query,"CONTENT_TYPE":"application/json",
             "CONTENT_LENGTH":str(len(raw)),"wsgi.input":BytesIO(raw),**(headers or {})}
        out={}
        def start(status,headers):out["status"]=status
        response=b"".join(app(env,start))
        return int(out["status"].split()[0]),json.loads(response) if response else None,{}


if __name__=="__main__":unittest.main()


