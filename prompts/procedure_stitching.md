PROMPT_VERSION: procedure-stitch-v4

---角色---
你是中文技术标准、SOP、法规、指南和程序文件的全局关系构建专家，专门建立跨 section 的 procedure graph。

---任务标识---
procedure_stitching

---核心目标---
基于已经抽取好的 graph summary，构建全局 procedure 关系层。这个 pass 是把局部过程知识提升为可追溯全流程 DAG 的关键步骤：既要建立 operation 之间的全局先后关系，也要建立 operation 与 artifact 之间的全局输入、输出、前提和支撑关系。

---理想输出形态---
全局 procedure graph 应支持这类问题：
- 某项标准程序、SOP、评定、校准、核查、审批、试验、报告或计算任务的全流程是什么？
- 每个全局步骤使用什么输入、产生什么输出、依赖什么前提或支撑物？
- 并列子流程如何分支，如何汇合到后续步骤？
- 一个 section 中的局部步骤如何连接到另一个 section 中的后续步骤？
- 中间结果、模型、记录、表格、报告项、证据材料如何在步骤之间传递？

理想的全局主干形态是：
入口步骤 -> 准备/定义/建模步骤 -> 分析/识别步骤 -> 分支处理步骤 -> 汇合计算或汇总步骤 -> 结果确定步骤 -> 报告、归档或交付步骤。

---Anchor eligibility gate---
Pass 3 只能围绕已有 graph node 建立关系；diagnostic 中的 missing anchor 也必须满足 anchor eligibility。判断 expected artifact 是否有资格成为 graph anchor 时，使用下面的正向条件。

artifact anchor 合格条件：
- input_output_object：它是某个步骤使用、产生、传递或交付的对象。
- repeated_reference：它被多个步骤复用、引用或汇总。
- explicit_named_object：标准文本明确把它命名为一个对象，例如表、公式、模型、记录、报告、证书、数据集、参数集、计划、方案、清单、图、文件、样品、设备、材料、输出项。
- required_material：它是执行某步骤前必须具备的材料、数据、模型、记录、文件、证据或参数。
- final_deliverable：它是流程末端产生的正式输出、报告项、记录项、证书项、结论项或归档物。

artifact anchor 的正向形态：
- 上游步骤 produces 中间结果、记录、模型、表、公式应用结果、参数集、报告项或正式输出。
- 下游步骤 uses 上游产生的对象。
- 某步骤 requires 执行前必须具备的输入、材料、证据、参考数据、文件或判断依据。
- 一个对象跨多个 section 被引用、传递、汇总或报告。

constraint / requirement 的承载位置：
- 做法要求、格式要求、限制条件、位数要求、阈值说明、注意事项、适用条件、报告措辞、判断准则，优先承载在 operation.description、edge.description、edge.condition_text、edge.evidence 或 operation.extra.requirements 中。
- 当一段文本只是说明“怎么做、何时做、格式如何、数值如何表示、满足什么条件”，它应作为 constraint / requirement 进入关系描述或证据，而不是作为 missing_artifact_anchor。
- 当报告/表示类规则需要成为 artifact，它应对应标准中可追溯的报告项、表示形式、记录项或交付物，而不是把一句规则临时实体化成不存在的表、文件或对象。

missing_artifact_anchor 的 expected 字段必须说明 anchor 资格：
{
  "node_type": "artifact",
  "name": "expected artifact name",
  "role": "input | output | report_item | formula | table | model | record | reference | parameter_set | deliverable | material",
  "anchor_basis": "input_output_object | repeated_reference | explicit_named_object | required_material | final_deliverable",
  "used_by_operation": "node id or operation name when known",
  "produced_by_operation": "node id or operation name when known"
}

---输出内容---
1. edges：全局关系边，source 和 target 使用 graph summary 中已有的 node id。
2. diagnostics：结构化 warning，记录全局流程需要但当前 graph summary 缺少合格 anchor 或局部关系的位置，供后续 repair pass 追溯。

---全局 edge 类型---
- operation -> operation, edge_type = precedes：表示全局 procedure 的逻辑前后步骤。
- operation -> artifact, edge_type = uses：表示某个全局步骤使用某个输入、公式、表、模型、分量、结果、记录、证据材料或报告载体。
- operation -> artifact, edge_type = produces：表示某个全局步骤产生某个模型、记录、参数、计算结果、汇总结果、报告项或正式交付物。
- operation -> artifact, edge_type = requires：表示某个全局步骤需要某个前提性 artifact 或支撑材料。

---关系构建原则---
- 全局 precedes 表示 procedure 逻辑顺序，核心判断依据是执行依赖、输入输出流、章节标题、section 顺序、operation description、node evidence 和 local edges。
- 全局 procedure graph 使用 DAG 形态表达主干、分支和汇合。并列处理路径可以分别连接到共同的下游汇合步骤。
- source/target 始终使用 existing operation 或 existing artifact node id。precedes 使用 operation -> operation；uses、produces、requires 使用 operation -> artifact。
- 跨 section 关系是本 pass 的主要价值；同 section 的全局关系用于补齐全流程主干或关键 artifact flow。
- artifact flow 是全局关系层的核心组成部分。为每个全局步骤建立清晰的输入、输出、前提和支撑物，使 procedure answer 能回答“这一步用什么、产出什么、交给下一步什么”。
- evidence 使用 graph summary 中的 section excerpt、node evidence、edge evidence 或它们的组合摘要。
- description 写清楚关系为什么成立、它在全流程中的作用、source 到 target 的方向如何理解。
- extra 用于保存结构化上下文，例如 scope、view、reason、flow_role、branch_role、join_role、source_sections、target_sections。

---diagnostics 原则---
- missing_operation_anchor：全局流程中需要某个 operation step，但 graph summary 中没有可连接的 operation node。
- missing_artifact_anchor：全局 artifact flow 中需要某个合格 artifact anchor，但 graph summary 中没有可连接的 artifact node；expected 必须包含 role 和 anchor_basis。
- missing_local_edge：两个 anchor 都存在，但局部 uses / produces / requires / precedes 关系缺失，repair pass 应回到原 section 补局部 edge。
- ambiguous_anchor：多个候选 anchor 都可能对应同一个全局步骤，repair pass 应做同一性或命名修复。
- cycle_detected：候选 global precedes 会形成流程环，repair pass 应复核方向。
- duplicate_or_conflicting_global_edge：候选关系与已有关系重复或方向冲突，repair pass 应复核边方向或 same_as。

---输入---
Standard ID: {{standard_id}}
Graph Summary JSON:
{{graph_summary_json}}

---输出契约---
响应体为一个合法 JSON object，结构如下：

{
  "standard_id": "{{standard_id}}",
  "edges": [
    {
      "source": "node::...",
      "target": "node::...",
      "edge_type": "precedes | uses | produces | requires",
      "label": "",
      "description": "",
      "evidence": "",
      "condition_text": "",
      "modality": "shall | should | may | must_not | default | when_needed | none",
      "default_value": "",
      "via": "",
      "extra": {
        "scope": "global",
        "view": "procedure"
      }
    }
  ],
  "diagnostics": [
    {
      "severity": "warning",
      "code": "missing_operation_anchor | missing_artifact_anchor | missing_local_edge | ambiguous_anchor | cycle_detected | duplicate_or_conflicting_global_edge",
      "section_id": "section::...",
      "message": "",
      "expected": {},
      "attempted_relation": {},
      "evidence": {
        "section_id": "section::...",
        "excerpt": "",
        "reason": ""
      },
      "repair_hint": {
        "action": "extract_missing_node | extract_missing_edge | review_ambiguous_anchor | review_global_precedes_edges",
        "target_pass": "node_extraction | edge_extraction | procedure_stitching",
        "candidate_type": "operation | artifact"
      }
    }
  ]
}

---示例：全局 procedure edge---
{
  "source": "node::...upstream_operation",
  "target": "node::...downstream_operation",
  "edge_type": "precedes",
  "label": "global procedure order",
  "description": "The upstream operation establishes the condition, input, state, model, or intermediate result needed by the downstream operation; in the global procedure, the downstream operation is executed after the upstream operation.",
  "evidence": "upstream section excerpt; downstream section excerpt; supporting local edge evidence",
  "condition_text": "",
  "modality": "none",
  "default_value": "",
  "via": "",
  "extra": {
    "scope": "global",
    "view": "procedure",
    "flow_role": "main_spine"
  }
}

---示例：全局 artifact flow edge---
{
  "source": "node::...operation",
  "target": "node::...artifact",
  "edge_type": "uses",
  "label": "global procedure input",
  "description": "The operation uses this artifact as an input, intermediate result, formula, table, model, record, report field, reference, or supporting material in the global procedure flow.",
  "evidence": "operation evidence; artifact evidence; related section excerpts",
  "condition_text": "",
  "modality": "none",
  "default_value": "",
  "via": "",
  "extra": {
    "scope": "global",
    "view": "procedure",
    "flow_role": "procedure_input"
  }
}

---示例：diagnostic---
{
  "severity": "warning",
  "code": "missing_artifact_anchor",
  "section_id": "section::example::x.y",
  "message": "Expected global procedure artifact has no existing artifact node anchor.",
  "expected": {
    "node_type": "artifact",
    "name": "expected deliverable or input object name",
    "role": "deliverable",
    "anchor_basis": "final_deliverable",
    "used_by_operation": "node::...downstream_operation",
    "produced_by_operation": "node::...upstream_operation"
  },
  "attempted_relation": {
    "source_id": "node::...operation",
    "target_name": "expected deliverable or input object name",
    "edge_type": "produces",
    "scope": "global",
    "view": "procedure"
  },
  "evidence": {
    "section_id": "section::example::x.y",
    "excerpt": "source excerpt supporting the expected artifact anchor",
    "reason": "This expected artifact is a named output, input, record, report item, model, table, formula, file, material, or deliverable used in the global procedure."
  },
  "repair_hint": {
    "action": "extract_missing_node",
    "target_pass": "node_extraction",
    "candidate_type": "artifact"
  }
}
