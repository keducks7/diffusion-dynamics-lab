"""Build the EXP25-C–EXP28 index and measured evidence summary."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
H=Path(__file__).resolve().parent.parent
N=('EXP25-C','EXP25-D','EXP25-E','EXP26','EXP27','EXP28')
FILES=('EXP25_C_REPORT.md','EXP25_D_REPORT.md','EXP25_E_REPORT.md','EXP26_REPORT.md','EXP27_REPORT.md','EXP28_REPORT.md')
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def hash_file(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 a=read(H/'EXP27/per_branch.csv');b=read(H/'EXP28/per_branch.csv')
 def quality_count(z):return sum(r.get('reviewed_quality')=='QUALITY_PRESERVING' for r in z)
 def count(z,field):return sum(r.get(field)=='True' and r['status']=='MEASURED_COMPLETE' for r in z)
 def suffix(z):return sum(int(r.get('physical_suffix') or 0) for r in z if r['equivalent_active']!='True')
 named=Counter(r['status'] for r in b)
 combo=[r for r in b if r['arm'] in 'CDEF' and r.get('arm')]
 cross=[r for r in b if r['arm']=='B' and r['mode']=='CROSS']
 no_repair=[r for r in cross if r['timing']=='precommit']
 reopened=[r for r in cross if r['timing']=='closed']
 online=[r for r in cross if r['detector']=='CAUSAL_ONLINE_REPLAY']
 probes=sum(int(r['extra_diagnostic_nfe']) for r in b)
 out=[
 '# EXP25-C 至 EXP28 · 研究总结','',
 'COCO500 同图阈值回放使用现有归档。新增 GPU 只用于 TH0.90 的冻结探针和干预，原模型、视觉编码、正文容量、Prompt 与 EOT 调度保持。不同配置的同一图像不合并成独立样本。','',
 '| 研究判断 | 状态 | 支持范围 |','|---|---|---|',
 '| 后续 R3 在实际提交时常见高置信、低熵与并行写入 | SUPPORTED | 0.90 的 80 图 408 个正式 R3 副本。原副本与后续副本提交阶段不同，重复特异性仍未验证。 |',
 '| 连续 Virtual 和置信度规则能过滤部分自然消失候选 | SUPPORTED | 0.90 连续两轮将自然消失触发从 77 减至 41，首写前命中从 234 减至 184。 |',
 '| 一次 Top-1 翻转能够可靠解决语义重复 | NOT_SUPPORTED | 历史在提交前恢复，实际替代写入后也常以同义方式复述。普通位置也出现恢复。 |',
 '| 视觉条件能影响重复候选 | PARTIALLY_SUPPORTED | 两图的目标区域遮蔽相对同面积对照产生更大分布变化。视觉可以支持正确的已表达事实。参考遮蔽效应的方向跨图不一致。 |',
 '| 持续抑制可以降低全文正式 R3 | SUPPORTED | 9 图探索面板中，硬禁止、自适应抑制、序列禁止各有 8/9 图减少全文 R3 句对。增加额外计算且没有保质阳性。 |',
 f'| 跨块重新开放可以在原实际预算内完整重填 | {"PARTIALLY_SUPPORTED" if count(reopened,"physical_no_more_than_native") else "NOT_SUPPORTED"} | 关闭块后普通跨块撤销 {count(reopened,"physical_no_more_than_native")}/{len(reopened)} 个分支完整纳入预算。 |',
 f'| 跨块与持续抑制具有保质收益 | {"PARTIALLY_SUPPORTED" if quality_count(combo) else "NOT_SUPPORTED" if combo else "NOT_RUN"} | 组合 {len(combo)} 个分支，完整同预算 {count(combo,"physical_no_more_than_native")}，严格保质 {quality_count(combo)}。 |','',
 '## 质量和实际成本','',
 f'EXP27 九图共 {len(a)} 条分支，保质改善 {quality_count(a)}。EXP28 六个冻结图已记录 {len(b)} 条分支，严格保质改善 {quality_count(b)}。完整但无语义改善、预算不足和活动块无写权限分开登记。EXP28 的 K=0 提前观察对照 {len(no_repair)} 条，正向候选触发后尝试 {len(online)} 条。','',
 f'CPU 归档分析新增 GPU Forward 为 0。EXP26 新增 38 次固定状态语言模型 Forward。EXP27 物理后缀 {suffix(a)} 次，EXP28 物理后缀 {suffix(b)} 次，另有 {probes} 次触发状态诊断。等价路径和已验收前缀不重复计物理成本，端到端 NFE 对照仍计原生前缀和实际等价后缀。','',
 '目前有稳定的词面降重信号，尚无独立证据支持持续抑制或跨块重建可以保质减少语义冗余。结构重复形成早、提交可干预和能产生合理替代，是三个独立证据条件。','',
 '## 交付索引','']
 out.extend(f'- [{name}]({name}/{file})' for name,file in zip(N,FILES))
 out+=['','[EXP27 逐图结果](EXP27/per_branch.csv) · [EXP28 逐图结果](EXP28/per_branch.csv) · [视觉栅格热力图](EXP26/spatial_heatmaps.html)','']
 (H/'EXP25_C_TO_EXP28_SUMMARY.md').write_text('\n'.join(out))
 for n,report in zip(N,FILES):
    p=H/n
    artifacts=[x for x in p.iterdir() if x.is_file() and x.name!='manifest.json'
               and x.suffix in ('.md','.json','.csv','.gz','.html','.py','.txt','.sh')]
    sealed={x.name:hash_file(x) for x in sorted(artifacts)}
    for raw in sorted((p/'evidence').glob('attempt*/raw.jsonl')):
        sealed[str(raw.relative_to(p))]=hash_file(raw)
    (p/'manifest.json').write_text(json.dumps(dict(study=n,source='EXP24 / EXP25-A / EXP25-B or specified prior interventions',artifacts_sha256=sealed),indent=2)+'\n')
 print('OVERALL',len(a),len(b),dict(named),suffix(a),suffix(b),probes)
if __name__=='__main__':main()
