"""Read P5-V evidence only; never starts GPU work or promotes partial results."""
import argparse,collections,gzip,json
from pathlib import Path

def summarize(rows):
 groups=collections.defaultdict(list)
 for row in rows:
  for r in row['records']:groups[(row['method'],row['steps_total'],r['visual_condition'],r['arm'],r['extra_nfe'])].append(r)
 result=[]
 for (method,steps,view,arm,budget),records in sorted(groups.items()):
  metrics={}
  for metric in ['metrics','content']:
   before='metrics_before' if metric=='metrics' else 'content_before';after='metrics_after' if metric=='metrics' else 'content_after'
   effects={}
   for kind in ['R1','R2','R3']:
    positive=sum(bool(r[before][kind]) for r in records);negative=len(records)-positive
    fixed=sum(bool(r[before][kind]) and not r[after][kind] for r in records);added=sum(not r[before][kind] and bool(r[after][kind]) for r in records)
    effects[kind]=dict(original_positive=positive,original_negative=negative,repaired=fixed,added=added,repair_rate=fixed/positive if positive else None,addition_rate=added/negative if negative else None,after_positive=sum(bool(r[after][kind]) for r in records))
   metrics[metric]=effects
  touched=[r for r in records if r['reconstructed_then_repeated'] is not None]
  result.append(dict(method=method,steps=steps,visual_condition=view,arm=arm,extra_nfe=budget,n=len(records),effects=metrics,duplicate_recreated=sum(r['reconstructed_then_repeated'] for r in touched),duplicate_recreated_denominator=len(touched),quality='pending independent grounding review'))
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);a=ap.parse_args();root=a.project/'outputs/p5v';report=a.project/'reports/P5V_REPETITION_REPAIR.md'
 rows=[];status=[]
 for phase in ['smoke10','n100']:
  for folder in sorted((root/phase).glob('*')) if (root/phase).exists() else []:
   passed=(folder/'complete.json').exists();n=0
   for f in sorted((folder/'attempt1').glob('*.json.gz')):
    # Each sample is written before the next starts. Incomplete gzip is not evidence.
    try:
     with gzip.open(f,'rt') as stream:r=json.load(stream)
    except (OSError,EOFError,json.JSONDecodeError):continue
    n+=1
    if phase=='n100':rows.append(r)
   status.append(dict(condition=folder.name,phase=phase,saved=n,complete=passed,failed=(folder/'failed.json').exists()))
 results=summarize(rows);root.mkdir(parents=True,exist_ok=True)
 (root/'analysis.json').write_text(json.dumps(dict(status=status,groups=results,quality_pending=True,overall_complete=False),ensure_ascii=False,indent=2))
 text='''# P5-V：dVLM Repetition Repair 可行性研究

本报告记录独立的最小T2M诊断。P4-A/P4-B尚未完成，P5不引用其未产生的机制结论，不改变已运行任务。

## 配置与数据

LLaDA-V固定版本a10ba1790083e10e07cfcab6e7be93e1823f5792，固定P2 COCO100顺序；Vanilla、Cache+CoTA++，L128/B128、Steps64优先、32压力测试、128补充；生成seed0、temperature0。六组共600份原始输出及最终128位轨迹状态已核对复用，不重新计入原生成实验。保留原始EOS位置与其后Token，不选择EOS及之后位置。

每条件先固定前10图Smoke Test，六条件均通过后进入固定100图，包含无重复样本，不筛选修复成功案例。修复最多8个有效生成位置；Random使用逐ID固定随机数、Low-confidence按同一完整Forward旧Token概率、Repetition-aware优先重复的后续副本，不足8位以低置信位置补齐，补齐情况保留。R3沿用原P2定义；另报P4内容词指标，不混成语义评审。

## A1：干预与成本

比较No Repair、Extra Denoising、Random Remask、Low-confidence Remask、Repetition-aware Remask。原No Repair零额外计算作为锚点；另外保留同预算No Repair身份Forward对照。每分支额外4或8次完整Forward：1次未Mask置信探测，2或6次仅填Mask的重建，1次终态概率审计。所有调用实际计数，总NFE=原生成NFE+额外Forward；视觉编码准备单独报告，不伪装等FLOPs或部署吞吐。

已全填充状态在原生mask-only规则下没有可提交位置，因此Extra Denoising可能与身份对照完全相同。这是对照定义的结果，不能据此声称优于所有可能的后处理，也不偷偷加入T2T改写。修复是显式诊断分支，保留原生参数和权重，非正式新算法。

修复首版统一绕过缓存，以完整原生层Forward重算，不复用陈旧KV或CoTA++生成时的局部特征。各分支开始于同一原始Token与同一视觉Prompt；结束恢复原KV对象、Forward方法、Hook注册及RNG，检查原状态未被污染。原P2保存的是IDs与轨迹，未保存原生最终KV；这里重建最终Token状态，并使用完整Forward，不能称为恢复了未保存的原生中间KV。

保留R1/R2/R3、R1/R2位置并集Coverage、修复/新增分母、逐Forward Mask/提交与置信度，以及重建后重复位置再次出现的比例。修复分母为原阳性、新增分母原阴性；EOS固定避免截断假修复。重建重复比例只在选中了原重复位置的输入上统计，不能混同语义重复反弹。

## A2：视觉条件

Real Image直接复用A1 Repetition-aware结果；Blank为同尺寸黑色RGB；Mismatched为固定100输入循环错配下一图，缩放到真实图几何以固定预处理与视觉Token数量。三者使用相同Prompt IDs、相同原始生成状态、相同Real Image选定修复位置和预算。记录实际视觉Token数、全生成位旧Token概率、选定位旧/新Token概率、重建文本与错配来源；视觉Token数不一致则拒绝放行，不把长度差异冒充视觉内容贡献。此错配包含缩放处理，应按该诊断范围解释。

## 运行与验收

CPU状态恢复、选择/EOS边界、固定预算及分母检查7项通过。新机4个独立CPU等待器按每GPU一条件部署；共享P4 GPU锁、完整进程清单和连续60秒空闲准入。P4模型恢复验收和待领取的P4-A条件优先；未通过GPU Smoke Test前不宣称可修复或状态已获GPU验收。失败保留attempt并阻断新领取，无无限重试。

图像描述质量需要结合真实图像盲评事实一致性、对象/属性/关系错误及信息损失。机器重复率和概率不能替代该评审；正式结果出现后生成审阅集合，不使用模型自信度冒充图像质量。

## 当前结果

'''
 if not status:text+='GPU实验尚未开始；等待模型IO验收与不影响P4的空闲资源。\n'
 else:
  text+='|阶段|条件|已保存输入|完整|失败|\n|---|---|---:|---|---|\n'
  for x in status:text+=f"|{x['phase']}|{x['condition']}|{x['saved']}|{x['complete']}|{x['failed']}|\n"
 if results:
  text+='\n正式结果目前可读，但不把未完成条件当完整集。配对分母见outputs/p5v/analysis.json；图像语义评审未完成。\n'
 text+='''
## 对研究问题的回答

- 重复是否可修复：待GPU实验与固定输入完整配对，当前不能作结论。
- 是否优于等预算额外去噪：待4/8额外Forward配对；须同时检查新增重复与内容损伤。
- 视觉是否有额外贡献：待Real/Blank/Mismatched同位置对照与真实图像一致性评审，概率变化本身不等于语义收益。
- 是否值得设计视觉引导算法：仅当修复收益超过等预算对照、没有明显内容损伤且视觉条件带来稳定贡献后，再讨论下一阶段。当前不提前开发正式算法。
'''
 report.parent.mkdir(parents=True,exist_ok=True);report.write_text(text);print(report)
if __name__=='__main__':main()
