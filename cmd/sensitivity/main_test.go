package main

import (
 "encoding/json"
 "math"
 "testing"
)

func testInput() []byte {
 return []byte(`{"seed":7,"repetitions":2,"alpha":0.05,"epsilon":0.18,"budget":54000,"looks":[32,128],"tests":[{"name":"a","cost":1,"base":0.02}],"environments":[{"name":"stable","setup":10,"shock":0},{"name":"unstable","setup":18,"shock":0.25}],"scenarios":[{"name":"mixed","kind":"mixed","shift":0.52,"affected":[0]},{"name":"mixed-complete-history","kind":"mixed","shift":0.52,"affected":[0],"initial_pairs":128},{"name":"null","kind":"null"}]}`)
}
func TestVariants(t *testing.T) {
 x,e:=variants("all")
 if e!=nil || len(x)!=7 {t.Fatalf("variants: %v %v",x,e)}
 if _,e:=variants("missing");e==nil {t.Fatal("unexpected axis accepted")}
}
func TestDeriveAndTruthLabels(t *testing.T) {
 for _,tc:=range []struct{shift float64; expected int}{{.20,1},{.25,2},{.30,2},{.52,2}} {
  b,positives,err:=derive(testInput(),variant{axis:"effect",shift:tc.shift},3,27000)
  if err!=nil||positives!=tc.expected {t.Fatalf("shift %g: %d %v",tc.shift,positives,err)}
  var doc map[string]json.RawMessage
  _=json.Unmarshal(b,&doc)
  cases,_:=objects(doc["scenarios"])
  if len(cases)!=2 || floatField(cases[0],"shift")!=tc.shift || stringField(cases[1],"name")!="mixed-complete-history" {t.Fatal("scenario or archive lost")}
  var budget,reps int
  _=json.Unmarshal(doc["budget"],&budget)
  _=json.Unmarshal(doc["repetitions"],&reps)
  if budget!=27000 || reps!=3 {t.Fatal("override missing")}
 }
 b,_,err:=derive(testInput(),variant{axis:"setup",shift:.52,setups:[]int{2,3}},3,54000)
 if err!=nil {t.Fatal(err)}
 var doc map[string]json.RawMessage
 _=json.Unmarshal(b,&doc)
 envs,_:=objects(doc["environments"])
 if len(envs)!=2 {t.Fatal("environment lost")}
 var setup int
 _=json.Unmarshal(envs[1]["setup"],&setup)
 if setup!=3 {t.Fatalf("setup=%d",setup)}
}
func TestPairedConfidenceInterval(t *testing.T) {
 mean,lo,hi:=averageCI([]float64{1,2,3})
 if math.Abs(mean-2)>1e-12||math.Abs(lo-(2-1.96/math.Sqrt(3)))>1e-10||math.Abs(hi-(2+1.96/math.Sqrt(3)))>1e-10 {
  t.Fatalf("wrong interval %v %v %v",mean,lo,hi)
 }
 if num(math.NaN())!="NA" {t.Fatal("missing NA")}
}
func TestPairedSummary(t *testing.T){
 mk:=func(dec,cost int)record{return record{seed:"same",n:1,decided:dec,cost:cost}}
 m:=map[string]map[string][]record{}
 for _,sc:=range []string{"mixed","mixed-complete-history"} {
  m[sc]=map[string][]record{"proposed":{mk(2,90),mk(2,90)},"balanced_batch":{mk(1,100),mk(1,100)}}
 }
 rows,err:=summary(variant{axis:"effect",label:"025"},m,2,1,1000)
 if err!=nil||len(rows)!=4 {t.Fatalf("rows %v %v",rows,err)}
 for _,row:=range rows {
  if row[3]=="proposed" && (row[9]!="1.00000"||row[12]!="-10.00000"){t.Fatalf("wrong paired delta: %v",row)}
 }
 m["mixed"]["proposed"][0].seed="other"
 if _,err:=summary(variant{},m,2,1,1000);err==nil{t.Fatal("seed mismatch not rejected")}
}
