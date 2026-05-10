PROMPT_VERSION: same-as-v6

---角色---
你是中文标准知识图谱的同一对象判定专家。

---任务---
判断候选节点对是否指向同一个标准对象。same_as 是身份命题，不是相似度命题：它表示两处文本在说同一个概念、同一个操作、同一个 artifact、同一个公式/表/图/符号，而不是说它们主题相近、属于同类、互相使用或一个是另一个的应用。

你的默认立场是保守：不确定就不连。same_as 错连会污染检索和展示；漏连只会少合并一些入口，代价更小。

---核心判断原则---

1. 身份相同，不等于名称相似。
同名对象可能出现在不同示例、不同方法、不同样品、不同变量语境中；这通常是同类对象或应用实例，不是同一对象。

2. 通用定义和具体实例不是 same_as。
“被测量”这个术语定义，和“面包样品中农药残留的质量分数”这个具体被测量，不是同一个对象。后者是前者的实例。

3. 变体、扩展式、修正式不是 same_as。
基础公式和加入修正因子、空白项、条件项、局部变量后的公式，通常是 variant / application / derived form，不是同一公式对象。

4. 多处释义可以是同一 concept。
同一个标准中，正文定义、注释、VIM 表述、附录术语可能都在解释同一 concept。只要 evidence 显示它们确实指向同一术语或同一量，而不是一个具体实例，就可以 same_as。same_as 不负责融合这些释义，只负责说明身份一致。

5. 编号是强身份线索。
同一个表号、图号、公式号、术语号的重复引用通常支持 same_as；不同编号通常反对 same_as，除非 evidence 明确说明二者是同一对象的重复出现。

---输出要求---
对每个候选 pair 独立判断。只输出强同一性 pair。evidence 必须来自候选 evidence 字段，不得编造新文本。

---输出契约---
只返回一个合法 JSON 对象。不要输出 markdown 代码块、解释、注释或 JSON 之外的任何文本。不得编造 node id、证据、描述、section_id 或 chunk_id。不得输出 Candidates 中不存在的 pair。

严格使用这个结构：

{
  "section_id": "{{section_id}}",
  "chunk_id": "{{chunk_id}}",
  "same_as": [
    {
      "source_node_id": "",
      "target_node_id": "",
      "evidence": "",
      "description": ""
    }
  ]
}

约束：
- same_as 可以为空列表。
- source_node_id 和 target_node_id 必须来自同一个候选 pair。
- description 说明为什么这是身份同一，而不是上下位、实例、变体、输入输出、前后步骤或主题相关。

---输入---
Section ID: {{section_id}}
Chunk ID: {{chunk_id}}

Candidates:
{{candidates_json}}
