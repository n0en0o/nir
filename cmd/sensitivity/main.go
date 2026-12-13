// Command sensitivity runs two reproducible factor sweeps on the existing Go simulator.
package main

import (
 "encoding/csv"
 "encoding/json"
 "flag"
 "fmt"
 "math"
 "os"
 "os/exec"
 "path/filepath"
 "sort"
 "strconv"
)

type variant struct {
 axis, label string
 shift float64
 setups []int
}
type record struct {
 seed string
 n, decided, cost int
 wrong bool
}
func val(v interface{}) json.RawMessage { b,_:=json.Marshal(v);return b }
func objects(raw json.RawMessage) ([]map[string]json.RawMessage,error) {
 var x []map[string]json.RawMessage
 err:=json.Unmarshal(raw,&x);return x,err
}
func stringField(m map[string]json.RawMessage,k string) string {
 var x string;_ = json.Unmarshal(m[k],&x);return x
}
func floatField(m map[string]json.RawMessage,k string) float64 {
 var x float64;_ = json.Unmarshal(m[k],&x);return x
}
func variants(mode string)([]variant,error){
 var v []variant
 if mode=="all"||mode=="effect" {
  for _,x:=range []struct{label string; delta float64}{{"020",.20},{"025",.25},{"030",.30},{"052",.52}} {
   v=append(v,variant{"effect",x.label,x.delta,nil})
  }
 }
 if mode=="all"||mode=="setup" {
  v=append(v,variant{"setup","cheap",.52,[]int{2,3}},
   variant{"setup","base",.52,[]int{10,18}},
   variant{"setup","expensive",.52,[]int{40,72}})
 }
 if len(v)==0{return nil,fmt.Errorf("unknown axis %q",mode)}
 return v,nil
}
func derive(data []byte,v variant,reps,budget int)([]byte,int,error){
 var d map[string]json.RawMessage
 if err:=json.Unmarshal(data,&d);err!=nil{return nil,0,err}
 scenarios,err:=objects(d["scenarios"])
 if err!=nil{return nil,0,err}
 var keep []map[string]json.RawMessage
 for _,s:=range scenarios {
  name:=stringField(s,"name")
  if name=="mixed"||name=="mixed-complete-history" {
   if stringField(s,"kind")!="mixed"{return nil,0,fmt.Errorf("%s is not mixed",name)}
   s["shift"]=val(v.shift);keep=append(keep,s)
  }
 }
 if len(keep)!=2{return nil,0,fmt.Errorf("expected mixed and mixed-complete-history scenarios")}
 d["scenarios"]=val(keep)
 envs,err:=objects(d["environments"]);if err!=nil{return nil,0,err}
 if len(envs)!=2{return nil,0,fmt.Errorf("expected two environments")}
 if v.setups!=nil {for i:=range envs {envs[i]["setup"]=val(v.setups[i])}}
 d["environments"]=val(envs)
 d["repetitions"]=val(reps);d["budget"]=val(budget)
 var eps float64;_ = json.Unmarshal(d["epsilon"],&eps)
 var affected []int
 if err:=json.Unmarshal(keep[0]["affected"],&affected);err!=nil{return nil,0,err}
 positives:=0
 for _,e:=range envs {if (1-floatField(e,"shock"))*v.shift>eps {positives+=len(affected)}}
 b,err:=json.MarshalIndent(d,"","  ")
 return append(b,'\n'),positives,err
}
func read(path string)(map[string]map[string][]record,error){
 f,err:=os.Open(path);if err!=nil{return nil,err};defer f.Close()
 rows,err:=csv.NewReader(f).ReadAll();if err!=nil{return nil,err}
 if len(rows)<2{return nil,fmt.Errorf("empty results: %s",path)}
 cols:=map[string]int{}
 for i,k:=range rows[0]{cols[k]=i}
 for _,k:=range []string{"scenario","method","repetition","seed","cost","any_error","positive_cells","negative_cells","undecided_positive","undecided_negative"}{
  if _,ok:=cols[k];!ok{return nil,fmt.Errorf("missing column %s",k)}
 }
 out:=map[string]map[string][]record{}
 for j,row:=range rows[1:] {
  get:=func(k string)string{return row[cols[k]]}
  integer:=func(k string)(int,error){return strconv.Atoi(get(k))}
  rep,e1:=integer("repetition");cost,e2:=integer("cost")
  pos,e3:=integer("positive_cells");neg,e4:=integer("negative_cells")
  uPos,e5:=integer("undecided_positive");uNeg,e6:=integer("undecided_negative")
  wrong,e7:=strconv.ParseBool(get("any_error"))
  if e1!=nil||e2!=nil||e3!=nil||e4!=nil||e5!=nil||e6!=nil||e7!=nil {
   return nil,fmt.Errorf("invalid values in row %d",j+2)
  }
  if rep<1||cost<0||uPos<0||uNeg<0||uPos>pos||uNeg>neg{return nil,fmt.Errorf("invalid counts in row %d",j+2)}
  scene,method:=get("scenario"),get("method")
  if out[scene]==nil{out[scene]=map[string][]record{}}
  out[scene][method]=append(out[scene][method],record{get("seed"),pos, pos+neg-uPos-uNeg,cost,wrong})
 }
 // Repetitions are emitted sequentially for each method by the simulator.
 return out,nil
}
func averageCI(a []float64)(float64,float64,float64){
 if len(a)==0{return math.NaN(),math.NaN(),math.NaN()}
 m:=0.0;for _,v:=range a{m+=v};m/=float64(len(a))
 if len(a)<2{return m,math.NaN(),math.NaN()}
 sum:=0.0;for _,v:=range a{sum+=(v-m)*(v-m)}
 d:=1.96*math.Sqrt(sum/float64(len(a)-1)/float64(len(a)))
 return m,m-d,m+d
}
func num(x float64)string{if math.IsNaN(x){return "NA"};return strconv.FormatFloat(x,'f',5,64)}
func summary(v variant,data map[string]map[string][]record,n,positive,budget int)([][]string,error){
 var output [][]string
 for _,scene:=range []string{"mixed","mixed-complete-history"} {
  methods:=data[scene];base:=methods["balanced_batch"]
  if len(base)!=n{return nil,fmt.Errorf("missing balanced_batch for %s",scene)}
  names:=make([]string,0,len(methods));for name:=range methods{names=append(names,name)};sort.Strings(names)
  for _,name:=range names{
   runs:=methods[name];if len(runs)!=n{return nil,fmt.Errorf("%s/%s: expected %d repeats, got %d",scene,name,n,len(runs))}
   var decs,costs,dDec,dCost []float64;errors:=0
   for i,r:=range runs{
    b:=base[i]
    if r.seed!=b.seed||r.n!=positive||b.n!=positive||r.cost>budget{return nil,fmt.Errorf("mismatched seed, truth or budget: %s/%s run %d",scene,name,i+1)}
    decs=append(decs,float64(r.decided));costs=append(costs,float64(r.cost))
    dDec=append(dDec,float64(r.decided-b.decided))
    dCost=append(dCost,float64(r.cost-b.cost))
    if r.wrong{errors++}
   }
   mDec,_,_:=averageCI(decs);mCost,_,_:=averageCI(costs)
   a,b,c:=averageCI(dDec);d,e,f:=averageCI(dCost)
   output=append(output,[]string{v.axis,v.label,scene,name,strconv.Itoa(n),strconv.Itoa(positive),
    num(mDec),num(mCost),num(float64(errors)/float64(n)),
    num(a),num(b),num(c),num(d),num(e),num(f)})
  }
 }
 return output,nil
}
func run()error{
 base:=flag.String("base","configs/study.json","base experiment JSON")
 out:=flag.String("out","results/sensitivity","output directory")
 mode:=flag.String("axis","all","all, effect, or setup")
 reps:=flag.Int("reps",200,"independent repetitions per scenario")
 budgetFlag:=flag.Int("budget",-1,"budget override (-1 = base value)")
 dry:=flag.Bool("dry-run",false,"generate configs without simulating")
 flag.Parse()
 if flag.NArg()!=0||*reps<1{return fmt.Errorf("invalid arguments")}
 content,err:=os.ReadFile(*base);if err!=nil{return err}
 var initial struct{Budget int}
 if err:=json.Unmarshal(content,&initial);err!=nil{return err}
 budget:=initial.Budget;if *budgetFlag>=0{budget=*budgetFlag}
 vv,err:=variants(*mode);if err!=nil{return err}
 if err:=os.MkdirAll(filepath.Join(*out,"configs"),0755);err!=nil{return err}
 all:=[][]string{}
 for _,v:=range vv{
  conf,positive,err:=derive(content,v,*reps,budget);if err!=nil{return err}
  name:=v.axis+"-"+v.label
  path:=filepath.Join(*out,"configs",name+".json")
  if err:=os.WriteFile(path,conf,0644);err!=nil{return err}
  if *dry {fmt.Printf("Wrote %s; positive cells: %d\n",path,positive);continue}
  dest:=filepath.Join(*out,name)
  cmd:=exec.Command("go","run","./cmd/simulator","-config",path,"-out",dest)
  cmd.Stdout=os.Stdout;cmd.Stderr=os.Stderr
  if err:=cmd.Run();err!=nil{return fmt.Errorf("%s: %w",name,err)}
  data,err:=read(filepath.Join(dest,"runs.csv"));if err!=nil{return err}
  lines,err:=summary(v,data,*reps,positive,budget);if err!=nil{return err}
  all=append(all,lines...)
 }
 if *dry{return nil}
 f,err:=os.Create(filepath.Join(*out,"sensitivity-summary.csv"));if err!=nil{return err}
 w:=csv.NewWriter(f)
 _=w.Write([]string{"axis","level","scenario","method","repetitions","positive_cells_per_run",
 "mean_decided","mean_cost","any_error_rate","delta_decided_vs_balanced",
 "delta_decided_low95","delta_decided_high95","delta_cost_vs_balanced",
 "delta_cost_low95","delta_cost_high95"})
 for _,row:=range all {if err:=w.Write(row);err!=nil{_ = f.Close();return err}}
 w.Flush();if err:=w.Error();err!=nil{_ = f.Close();return err}
 if err:=f.Close();err!=nil{return err}
 fmt.Println("Results: "+filepath.Join(*out,"sensitivity-summary.csv"))
 return nil
}
func main(){if err:=run();err!=nil{fmt.Fprintln(os.Stderr,"sensitivity:",err);os.Exit(1)}}
