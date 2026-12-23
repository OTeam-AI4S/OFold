# License FAQ

[中文翻译](#zh) (for convenience only; the English version prevails)

This License FAQ (Frequently Asked Questions) clarifies the terms and conditions governing the use of the materials in the OFold project (the "OFold") provided by the Valhalla Technology (also known as Valhalla) ("we," "us," or "our").
This FAQ serves as an addendum to, and is incorporated by reference into, the [GNU Affero General Public License (AGPL)](license.md) (the "License").
This FAQ and the License together constitute the entire agreement (the "Agreement") between you and us regarding your use of OFold.
Capitalized terms used but not defined in this FAQ have the meanings given to them in the AGPL.

## 0. Summary of Key Points

This summary highlights the key aspects of our license.
For more detailed information, please refer to the corresponding sections below and read the [License](license.md).

<div class="grid cards" markdown>

!!! question "What are source code and object code in OFold?"

    The Source Code includes all materials necessary to develop, train, evaluate, and run a model, including data, code, configuration, and documentation.
    The Object Code includes model weight files and compiled code.

    [:octicons-arrow-right-24: What are source code and object code in OFold?](#1-what-are-source-code-and-object-code-in-ofold)

!!! question "Am I required to share my trained model?"

    If you Convey model weight files hosted and distributed by OFold, you must convey those weight files under the Agreement, along with the Corresponding Source.
    If you Convey modified versions of such weight files (for example, fine-tuned weights), you must convey those modified weight files under the Agreement, along with the Corresponding Source.
    These obligations apply regardless of whether you used OFold, a third-party library, or a customized training pipeline to produce the conveyed weights.

    [:octicons-arrow-right-24: Am I required to share my trained model?](#2-am-i-required-to-share-my-trained-model)

!!! question "Am I required to share the data used for training?"

    If you Convey any model weights covered by Section 2, you must also provide to recipients under the Agreement any training datasets you used to train, update, or modify those weights, excluding data used solely for evaluation as clarified in Section 3.

    [:octicons-arrow-right-24: Am I required to share the data used for training?](#3-am-i-required-to-share-the-data-used-for-training)

!!! question "Do I need to acknowledge OFold?"

    We strongly encourage acknowledgement whenever Valhalla Technology contributes to your work.
    Citation is strongly requested for all research papers and becomes mandatory only as a condition of additional permissions granted in Section 5 or Section 8.
    Reasonable author attribution in Appropriate Legal Notices is required in certain distributed interactive interfaces.

    [:octicons-arrow-right-24: Do I need to acknowledge OFold?](#4-do-i-need-to-acknowledge-ofold)

!!! question "Can I publish research papers using OFold?"

    If your manuscript or supplements include OFold materials (as described in Section 5), then the manuscript and supplements must be distributed under the License unless an additional permission applies.
    Section 5 and Section 8 grant additional permissions to enable publication in certain venues under manuscript-sharing licenses, subject to Section 6.
    If you cannot comply with the License and do not qualify for an additional permission, you may not distribute the manuscript or supplements with OFold materials.

    [:octicons-arrow-right-24: Can I publish research papers using OFold?](#5-can-i-publish-research-papers-using-ofold)

!!! question "Is there any restriction on publishing research papers in certain venues?"

    Yes, there are restrictions on publishing research papers in certain venues under the additional permissions granted by this FAQ.
    Section 6 limits only additional permissions granted by this FAQ.
    Section 6 does not restrict publication under the [License](license.md) itself.

    [:octicons-arrow-right-24: Restrictions on Publishing Research Papers in Certain Venues](#6-restrictions-on-publishing-research-papers-in-certain-venues)

!!! question "Can I use OFold for commercial purposes?"

    Yes, you can use OFold for commercial purposes under the terms of the Agreement.
    If you prefer commercial use without the obligations that apply when you Convey covered materials, you must obtain a separate license.

    [:octicons-arrow-right-24: Can I use OFold for commercial purposes?](#7-can-i-use-ofold-for-commercial-purposes)

!!! question "Are there special permissions for OFold Collaborators?"

    Yes, recognized Collaborators are granted specific additional permissions pursuant to Section 7 of the License.
    These permissions are subject to the stated conditions and to Section 6.

    [:octicons-arrow-right-24: Are there special permissions for OFold Collaborators?](#8-are-there-special-permissions-for-ofold-collaborators)

</div>

## 1. What are source code and object code in OFold?

For all materials in the OFold project, the following definitions clarify and supplement those found in the [License](license.md).

> [!TIP] Scope of materials hosted by OFold
> Unless explicitly stated otherwise in the relevant model card, dataset card, file header, directory notice, or accompanying LICENSE/NOTICE, all model weights, datasets, code, configuration, and documentation hosted and distributed by OFold are provided under the Agreement.
> If we host any specific item under different terms in the future, we will explicitly label that item, and the stated terms will control for that item.

> [!IMPORTANT] Source Code
> **Source Code** refers to the preferred form of the licensed materials for making modifications thereto, consistent with Section 1 of the License.
> It encompasses all materials necessary for developing, training, evaluating and running the models.

Source Code includes, but is not limited to:

- **Data**: The datasets, in the form needed for processing, that are required for training, evaluating, or running the models provided or generated as part of the licensed materials.
- **Code**: All source code for scripts, programs, libraries (including model architecture and pipeline definitions), and utilities required to process data, train models, perform evaluations, deploy the models, or otherwise operate and modify the licensed materials.
- **Configuration**: Configuration files, settings parameters, environmental specifications, and any scripts used to control the installation, compilation, training, evaluation, running, or execution processes related to the licensed materials.
- **Documentation**: Interface definition files, build instructions, manuals, guides, research papers and technical reports distributed by OFold as part of the licensed materials describing the specific methodologies, architectures and parameters used, and any other technical documentation necessary to understand, install, operate, and modify the licensed materials.

_Providing the Source Code as defined here is necessary to satisfy the requirement to provide the "Corresponding Source" under the Agreement (and where applicable, under the License) when conveying Object Code._

> [!IMPORTANT] Object Code
> **Object Code** refers to any form of the licensed materials that is not Source Code.

Object Code primarily includes, but is not limited to:

- **Model Weights**: The numerical parameters representing the learned state of a model after training (e.g., files in SafeTensors, HDF5, or similar formats).
  This includes all model weights provided or hosted by OFold except for those stated otherwise.
  This also includes any fine-tuned model weights derived from model weights provided or hosted by OFold.
- **Compiled Code**: Any executable software code not in human-readable source form, like compiled C++ extensions sometimes found in Python packages.

_For model weights treated as Object Code in OFold, you may use the upstream weights you received as the starting point for determining Corresponding Source. You need not obtain unpublished data used solely for upstream pretraining._

Understanding this distinction helps clarify your obligations under the Agreement.
For instance, if you Convey Object Code (like model weights), you must also ensure the corresponding Source Code (including the necessary data, code, configuration, and documentation) is available under the terms of the Agreement.

## 2. Am I required to share my trained model?

If you Convey model weights covered by the Agreement, you must convey those weights under the Agreement, along with the Corresponding Source.

As explained in Section 1 of this FAQ, model weights are treated as Object Code in OFold.
Whenever you Convey Object Code under the Agreement, you must also provide the Corresponding Source.
If you start from upstream weights, identify the exact version and where to obtain it, and make the accompanying Corresponding Source available to recipients.
Corresponding Source includes the code, configuration, scripts, and data needed to reproduce your changes (including format conversion or quantization) and to install, run, and modify the conveyed weights.

If you modify OFold and you provide users remote interaction with your modified version through a computer network, you must comply with Section 13 of the License by offering the Corresponding Source of your modified version to those users.
This Section 13 obligation concerns remote interaction with the modified OFold Program itself.

Section 3 specifies the training-data requirement.

## 3. Am I required to share the data used for training?

If you Convey model weights covered by the Agreement, you must also provide to recipients under the Agreement any training datasets you used to train, update, or modify those weights, excluding data used solely for evaluation as clarified below.

As explained in Section 1 of this FAQ, training datasets are treated as Source Code in OFold.
Accordingly, whenever you are required to provide Corresponding Source under the Agreement, the required Corresponding Source includes the data needed to reproduce your own training steps, including fine-tuning, retraining, or distillation, as clarified in Section 1 of this FAQ.

This requirement applies only to data you used to train, update, or modify the conveyed model weights.
Data used solely for evaluation is not required under this provision, provided it was not also used for training.

If the required training data cannot be provided to recipients under the Agreement, you may not Convey the resulting weights under the Agreement.

## 4. Do I need to acknowledge OFold?

We strongly encourage acknowledgement whenever Valhalla Technology contributes to your work.
This section distinguishes

- (a) what we strongly request as a community norm, and
- (b) what becomes mandatory as a condition of additional permissions granted by this FAQ.

> [!NOTE]
> We strongly encourage formal citation in any research paper that uses OFold.
> If you publish a paper solely under the [License](license.md), citation is not a condition of license compliance, but it is strongly requested.
> If you rely on an additional permission in Section 5 or Section 8, formal citation is a condition of that additional permission.

When citation is required under this FAQ (e.g., as a condition of an additional permission in Section 5 or Section 8), it must include, at a minimum, the project name (“OFold”) and a link to the official repository or website.
If the venue does not support formal citations, the project name and link must instead appear in the acknowledgments section.

> [!IMPORTANT]
> If you Convey a program that incorporates OFold, you must preserve a reasonable author attribution for OFold in the Appropriate Legal Notices.

If the Program has an interactive user interface, it must display Appropriate Legal Notices.
Those notices must include a reasonable author attribution for OFold, including the project name and a link to the official repository or website.

For command-line programs, this attribution must be shown prominently at startup and be available via `--help`, `--version`, or `--about` where applicable.
For web services, this attribution must be shown prominently on the main page or another readily accessible location.

For libraries or non-interactive components, this attribution must be shown prominently in the documentation and, if the component provides any interactive interface, in that interface.

## 5. Can I publish research papers using OFold?

> [!IMPORTANT]
> As clarified in Section 1, Documentation is part of Source Code in OFold.
> Accordingly, if your manuscript or supplements include OFold materials (i.e., contain or reproduce OFold code, weights, datasets, documentation text, figures, or other OFold materials), then the manuscript and supplements are treated as Documentation distributed with those OFold materials.
> This requirement concerns manuscripts and supplements that include OFold materials, not separate and independent works that are merely distributed alongside OFold.
> Therefore, absent an additional permission, the manuscript and supplements that include OFold materials must be distributed under the License to the extent the manuscript or supplements contain or reproduce OFold materials, as part of the same distribution of those OFold materials.
> If you cannot comply with the License, you may not distribute the manuscript or supplements with OFold materials under the Agreement.

This section grants additional permissions under Section 7 of the License for specific publication scenarios in which authors prefer to release manuscripts under manuscript-sharing licenses.
For avoidance of doubt, the additional permissions in this Section 5 apply only to the manuscript text and other documentary materials.
They do not alter the License that governs any OFold code, model weights, or datasets that you Convey, which remain under the Agreement unless explicitly stated otherwise.

> [!IMPORTANT]
> If you rely on any additional permission in this Section 5, formal citation as described in Section 4 is a condition of that additional permission.
> Any additional permission granted in this Section 5 remains subject to Section 6.

> [!TIP] Diamond Open Access
> Diamond open access venues are permitted under the additional permissions below.

You may publish manuscripts that Convey OFold materials in fully open access journals, conferences, or platforms that do not charge fees to either authors or readers.

The public version of the manuscript must be made available under a license that permits sharing of manuscripts.
You may use one of the following licenses.

- GNU Free Documentation License (GFDL)
- Creative Commons licenses
- OSI-approved licenses

This permission is granted as an additional permission under Section 7 of the [License](license.md).

> [!WARNING] Non-Profit
> Certain non-profit venues are permitted under the additional permissions below.

You may publish manuscripts that Convey OFold materials in certain non-profit journals, conferences, or platforms.

This includes the following venues.

- eLife

This permission is granted as an additional permission under Section 7 of the [License](license.md).

> [!CAUTION] Closed-Access / Author-Fee
> Closed-access or author-fee venues often make compliance impossible.

We do not endorse publishing OFold materials in closed-access or author-fee venues.

If a venue’s terms would prevent you from complying with the License for any OFold materials you Convey in connection with the publication, you must obtain a separate written license agreement from us prior to submission or publication.
Such an agreement may involve conditions such as co-authorship or financial contributions to the project.

## 6. Restrictions on Publishing Research Papers in Certain Venues

> [!IMPORTANT]
> This section limits only additional permissions granted by this FAQ.
> This section does not restrict publication under the [License](license.md) itself.
> If you Convey OFold materials as part of a publication and you comply with the License for those materials, Section 6 does not apply.

Accordingly, Section 6 constrains only the additional permissions in Section 5 and Section 8.
Section 6 also constrains any separate written license agreement that incorporates or references this FAQ, unless that separate agreement expressly states otherwise in writing.

We believe that free and open access to research is a cornerstone of the machine learning community.
Inspired by the [Statement on Nature Machine Intelligence](https://openaccess.engineering.oregonstate.edu), and by the ongoing culture of [zero-cost open access](https://diamasproject.eu), we hold that research should be universally accessible without barriers to authors or readers.

The following publication venues adopt closed-access or author-fee models that contradict these fundamental values.
We view such practices as a regressive step in the evolution of machine learning research dissemination, one that undermines community efforts to foster open collaboration and knowledge sharing.

- Nature Machine Intelligence

Notwithstanding Sections 5 and 8, none of the additional permissions granted by this FAQ authorize submission or publication of a manuscript that Conveys OFold materials in the venues listed above.
You may submit or publish such a manuscript in the venues listed above only if you have a separate written license agreement from us that expressly permits publication notwithstanding this Section 6.

We strongly discourage publishing work that Conveys OFold materials in the venues listed above.

## 7. Can I use OFold for commercial purposes?

Yes.
You may use OFold for commercial purposes, provided you comply with the Agreement.

If you Convey modified OFold materials, you must provide the Corresponding Source and related artifacts required by the License and this FAQ.

Where applicable, this includes training data as clarified in Section 3 and model weights as clarified in Section 2.

If you prefer commercial use without making such materials available under the License, you must obtain a separate written license agreement from us.
Please contact [license@valtech.ai](mailto:license@valtech.ai) for details.

## 8. Are there special permissions for OFold Collaborators?

Yes.
If you are recognized as a Collaborator by the Valhalla Technology, you are entitled to the following additional permissions granted under Section 7 of the [License](license.md).

> [!TIP] Internal network use waiver
> Notwithstanding Section 13 of the License, Collaborators receive a waiver of the obligation to offer Corresponding Source to users interacting remotely through a computer network with a modified version of OFold, provided that the interaction is solely for internal research and development within the Collaborator’s team.
> This waiver does not apply to external users, public deployments, or Conveyance.

> [!TIP] Expanded permission for publishing papers
> Collaborators may publish manuscripts that Convey OFold materials in any peer-reviewed scientific venue, including journals and conference proceedings, regardless of access model or author fees.
> This expanded permission is granted as an additional permission under Section 7 of the [License](license.md).
> This expanded permission remains subject to Section 6 of this FAQ.
> This expanded permission affects only the licensing of the manuscript and supplementary documentation, and does not alter the License that governs any OFold materials you Convey.
> As a condition of this expanded permission, you must comply with the acknowledgement and citation requirements in Section 4.

> [!IMPORTANT] Source release timing related to publications
> This additional permission concerns the timing of _public release_ of publication-related modifications.
> It does not delay any obligation under the License to provide Corresponding Source to recipients upon Conveyance, or to remote users upon network interaction under Section 13.
> If your modifications are utilized in research described in a manuscript, you must make the Corresponding Source for those publication-related modifications publicly available upon the first of the following events.
>
> - The manuscript’s formal acceptance for publication in a peer-reviewed venue.
> - 366 days have passed since the manuscript was first posted on a public preprint server.
>
> You must make the public release immediately upon the first applicable trigger event.
> If modifications are Conveyed or made available for remote interaction through a computer network in ways not tied to a publication or preprint, the standard timing rules of the License apply.

> [!NOTE] General conditions for Collaborator permissions
> These permissions are granted only to active, invited Collaborators recognized by the Valhalla Technology.
> These permissions are non-transferable and non-sublicensable.
> All other provisions of the License and this FAQ remain in full force and effect unless explicitly modified above.
> The Valhalla Technology may grant additional case-specific permissions through written communication.

## 9. How can I use OFold if my organization forbids the use of code under the AGPL License?

Certain organizations, such as [Google](https://opensource.google/documentation/reference/using/agpl-policy), prohibit the use of AGPL-licensed code.
If you are affiliated with an organization that disallows the use of AGPL-licensed software, you must obtain a separate license from us to use OFold.

To request a separate license, please contact us at [license@valtech.ai](mailto:license@valtech.ai).

## 10. Do we make updates to this FAQ?

> [!TIP] "In Short"
> Yes, we will update this FAQ as necessary to stay compliant with relevant laws.

We may update this license FAQ from time to time.
The updated version will be indicated by an updated 'Last Revised Time' at the bottom of this license FAQ.
If we make any material changes, we will notify you by posting the new license FAQ on this page.
We are unable to notify you directly as we do not collect any contact information from you.
We encourage you to review this license FAQ frequently to stay informed of how you can use our data, models, code, configuration, and documentation.

Last Revised Time: 2026-12-27

---

<a id="zh"></a>

## 许可协议常见问题解答

!!! warning "这是一个自动生成的翻译"

    本文内容为翻译版本，旨在为用户提供方便。
    我们已经尽力确保翻译的准确性。
    但请注意，翻译内容可能包含错误，仅供参考。
    请以英文原文为准。

    为满足合规性与执法要求，翻译文档中的任何不准确或歧义之处均不具有约束力，也不具备法律效力。

本许可协议常见问题解答（Frequently Asked Questions，FAQ）用于澄清 Valhalla 团队（亦称 Valhalla）（“我们”、“我方”或“我们的”）在 OFold 项目（“OFold”）中提供之材料的使用条款与条件。
本 FAQ 作为 [GNU Affero 通用公共许可证（AGPL）](license.md)（“许可证（License）”）的补充文件，并以引用方式并入该许可证。
本 FAQ 与许可证共同构成你与我们就使用 OFold 所达成的完整协议（“协议（Agreement）”）。
本 FAQ 中使用但未定义之首字母大写术语，具有 AGPL 中赋予之含义。

<a id="zh-0-summary-of-key-points"></a>

### 0. 要点摘要

本节概述本许可证的关键要点。
如需更详细信息，请参阅下文对应章节并阅读[许可证](license.md)。

<div class="grid cards" markdown>

!!! question "OFold 中的源代码与目标代码是什么？"

    源代码（Source Code）包括开发、训练、评估与运行模型所需的全部材料，包括数据、代码、配置与文档。
    目标代码（Object Code）包括模型权重文件与编译后的代码。

    [:octicons-arrow-right-24: OFold 中的源代码与目标代码是什么？](#zh-1-what-are-source-code-and-object-code-in-ofold)

!!! question "我是否必须共享我训练得到的模型？"

    若你传播（Convey）由 OFold 托管并分发的模型权重文件，则你必须在协议条款下传播这些权重文件，并同时提供相应源代码（Corresponding Source）。
    若你传播上述权重文件的修改版本（例如微调后的权重），则你必须在协议条款下传播这些修改后的权重文件，并同时提供相应源代码（Corresponding Source）。
    无论你是使用 OFold、第三方库，或自定义训练流水线来生成被传播的权重，上述义务均适用。

    [:octicons-arrow-right-24: 我是否必须共享我训练得到的模型？](#zh-2-am-i-required-to-share-my-trained-model)

!!! question "我是否必须共享用于训练的数据？"

    若你传播第 2 节所涵盖的任何模型权重，则你还必须在协议条款下向接收者提供你用于训练、更新或修改该等权重的任何训练数据集，并排除仅用于评估的数据（详见第 3 节的澄清）。

    [:octicons-arrow-right-24: 我是否必须共享用于训练的数据？](#zh-3-am-i-required-to-share-the-data-used-for-training)

!!! question "我是否需要致谢 OFold？"

    当 OFold 对你的工作有贡献时，我们强烈鼓励你进行致谢。
    我们强烈建议所有研究论文进行引用，但仅在你依赖第 5 节或第 8 节所授予的额外许可时，引用才构成该额外许可的强制条件。
    在某些已分发的交互式界面中，适当的法律声明（Appropriate Legal Notices）中需要保留合理的作者署名信息（author attribution）。

    [:octicons-arrow-right-24: 我是否需要致谢 OFold？](#zh-4-do-i-need-to-acknowledge-ofold)

!!! question "我可以使用 OFold 发表研究论文吗？"

    若你的手稿或补充材料包含 OFold 材料（如第 5 节所述），则除非适用额外许可，否则手稿与补充材料必须在许可证条款下分发。
    第 5 节与第 8 节在第 6 节约束下授予额外许可，以便在特定场所依据“手稿共享许可”发表。
    若你无法遵守许可证且不满足额外许可条件，则你不得在包含 OFold 材料的情况下分发该手稿或补充材料。

    [:octicons-arrow-right-24: 我可以使用 OFold 发表研究论文吗？](#zh-5-can-i-publish-research-papers-using-ofold)

!!! question "在某些出版场所发表研究论文是否存在限制？"

    是的，本 FAQ 授予的额外许可在某些出版场所有相应限制。
    第 6 节仅限制本 FAQ 授予的额外许可。
    第 6 节不限制你在[许可证](license.md)本身框架下的发表。

    [:octicons-arrow-right-24: 在某些出版场所发表研究论文的限制](#zh-6-restrictions-on-publishing-research-papers-in-certain-venues)

!!! question "我可以将 OFold 用于商业目的吗？"

    可以，你可以在协议条款下将 OFold 用于商业目的。
    若你希望在不承担传播受覆盖材料时所适用义务的情况下进行商业使用，你必须获得我们单独授予的许可。

    [:octicons-arrow-right-24: 我可以将 OFold 用于商业目的吗？](#zh-7-can-i-use-ofold-for-commercial-purposes)

!!! question "OFold 协作者是否有特殊许可？"

    是的，经认可的协作者将依据许可证第 7 节获得特定额外许可。
    这些许可受所述条件与第 6 节约束。

    [:octicons-arrow-right-24: OFold 协作者是否有特殊许可？](#zh-8-are-there-special-permissions-for-ofold-collaborators)

</div>

<a id="zh-1-what-are-source-code-and-object-code-in-ofold"></a>

### 1. 在 OFold 中，什么是源代码和目标代码？

对于 OFold 项目中的所有材料，下列定义用于澄清并补充[许可证](license.md)中的定义。

> [!TIP] OFold 托管材料的范围
> 除非在相关模型卡、数据集卡、文件头、目录说明或随附的 LICENSE/NOTICE 中另有明确声明，否则所有由 OFold 托管并分发的模型权重、数据集、代码、配置与文档均在本协议下提供。
> 若我们未来以不同条款托管任何特定项目，我们将对该项目作出明确标注，并以标注条款为准。

> [!IMPORTANT] 源代码（Source Code）
> **源代码（Source Code）** 是指受许可材料用于进行修改的首选形式，且与许可证第 1 条保持一致。
> 源代码（Source Code）涵盖开发、训练、评估与运行模型所需的全部材料。

源代码（Source Code）包括但不限于：

- **数据（Data）**：以处理所需的形式提供的、训练、评估或运行受许可材料所提供或生成模型所需的数据集。
- **代码（Code）**：处理数据、训练模型、执行评估、部署模型或以其他方式运行与修改受许可材料所需的全部源代码脚本、程序、库（包括模型结构与流水线定义）及工具。
- **配置（Configuration）**：与受许可材料相关的安装、编译、训练、评估、运行或执行过程所需的配置文件、参数设置、环境规范及控制脚本。
- **文档（Documentation）**：接口定义文件、构建说明、手册、指南、作为受许可材料一部分由 OFold 分发的研究论文与技术报告（用于描述具体方法、结构与参数），以及理解、安装、运行与修改受许可材料所需的其他技术文档。

_按上述定义提供源代码（Source Code），是在传播目标代码（Object Code）时满足协议项下提供“相应源代码（Corresponding Source）”要求所必需的（在适用情况下亦用于满足许可证项下之对应要求）。_

> [!IMPORTANT] 目标代码（Object Code）
> **目标代码（Object Code）** 是指不属于源代码（Source Code）的任何形式之受许可材料。

目标代码（Object Code）主要包括但不限于：

- **模型权重（Model Weights）**：训练后表征模型学习状态的数值参数（例如 SafeTensors、HDF5 或类似格式文件）。
  这包括除非另有声明之外所有由 OFold 提供或托管的模型权重。
  这也包括从由 OFold 提供或托管的模型权重派生的任何微调模型权重。
- **编译代码（Compiled Code）**：非人类可读的可执行软件代码，例如 Python 包中可能包含的已编译 C++ 扩展。

_对于在 OFold 中被视为目标代码（Object Code）的模型权重，确定相应源代码（Corresponding Source）的范围时，可将收到的上游权重作为起点，无需取得仅用于上游预训练的未公开数据。_

理解上述区分有助于澄清你在本协议项下的义务。
例如，若你传播目标代码（Object Code）（如模型权重），则你还必须确保相应的源代码（Source Code）（包括必要的数据、代码、配置与文档）亦在协议条款下可获得。

<a id="zh-2-am-i-required-to-share-my-trained-model"></a>

### 2. 我是否必须共享我训练得到的模型？

若你传播本协议所涵盖的模型权重，则你必须在本协议条款下传播这些权重，并同时提供相应源代码（Corresponding Source）。

如本 FAQ 第 1 节所述，模型权重在 OFold 中被视为目标代码（Object Code）。
每当你依据本协议传播目标代码（Object Code）时，你亦必须提供相应源代码（Corresponding Source）。
若你使用了上游权重，请注明确切版本及获取方式，并向接收者提供上游随附的相应源代码。
相应源代码包括复现你的改动（包括格式转换或量化）以及安装、运行和修改所传播权重所需的代码、配置、脚本和数据。

若你修改 OFold 且你通过计算机网络向用户提供对你修改版本的远程交互，则你必须遵守许可证第 13 节。
你必须向与该修改版本远程交互的所有用户提供获得你该修改版本相应源代码（Corresponding Source）的机会。
本第 13 节义务所指向的是对“修改后的 OFold 程序（Program）”本身的远程交互。

第 3 节进一步规定训练数据要求。

<a id="zh-3-am-i-required-to-share-the-data-used-for-training"></a>

### 3. 我是否必须共享用于训练的数据？

若你传播本协议所涵盖的模型权重，则你还必须在本协议条款下向接收者提供你用于训练、更新或修改该等权重的任何训练数据集，并排除仅用于评估的数据（详见下文澄清）。

如本 FAQ 第 1 节所述，训练数据集在 OFold 中被视为源代码（Source Code）。
因此，当你依据本协议需要提供相应源代码（Corresponding Source）时，所需相应源代码（Corresponding Source）应包含复现你所进行的训练（包括微调、再训练或蒸馏）所需的数据，并如本 FAQ 第 1 节所澄清。

该要求仅适用于你在训练、更新或修改所传播权重时使用的数据。
仅用于评估的数据不在本条要求之列，前提是该数据未同时用于训练。

若所需训练数据无法在本协议项下向接收者提供，则你不得在本协议项下传播相应权重。

<a id="zh-4-do-i-need-to-acknowledge-ofold"></a>

### 4. 我是否需要致谢 OFold？

当 OFold 对你的工作有贡献时，我们强烈鼓励你进行致谢。
本节区分以下两类内容：

- (a) 作为社区规范我们强烈请求的内容，以及
- (b) 仅在你依赖本 FAQ 授予的额外许可时才成为强制条件的内容。

> [!NOTE]
> 我们强烈建议任何使用 OFold 的研究论文对 OFold 进行正式引用。
> 若你仅依据[许可证](license.md)发表论文，则引用不是许可证合规条件，但我们强烈请求你进行引用。
> 若你依赖第 5 节或第 8 节的额外许可，则正式引用是该额外许可的条件。

当本 FAQ 要求引用时（例如作为第 5 节或第 8 节额外许可的条件），引用至少必须包含项目名称（“OFold”）与官方仓库或网站链接。
若出版场所不支持正式引用，则项目名称与链接必须改为出现在致谢部分。

> [!IMPORTANT]
> 若你传播包含 OFold 的程序，你必须在适当的法律声明（Appropriate Legal Notices）中保留对 OFold 的合理作者署名信息。

若程序具有交互式用户界面，则其必须展示适当的法律声明（Appropriate Legal Notices）。
该等声明必须包含对 OFold 的合理作者署名信息，包括项目名称与官方仓库或网站链接。

对于命令行程序，该署名应在启动时显著展示，并在适用情况下可通过 `--help`、`--version` 或 `--about` 获取。
对于网络服务，该署名应在主页或其他易于访问的位置显著展示。

对于库或非交互组件，该署名应在文档中显著展示，并在组件提供任何交互界面时在该界面中显著展示。

<a id="zh-5-can-i-publish-research-papers-using-ofold"></a>

### 5. 我可以使用 OFold 发表研究论文吗？

> [!IMPORTANT]
> 如第 1 节所述，文档（Documentation）属于 OFold 源代码（Source Code）的一部分。
> 因此，若你的手稿或补充材料包含 OFold 材料（即包含或复制 OFold 的代码、权重、数据集、文档文本、图表或其他 OFold 材料），则该手稿与补充材料将被视为与这些 OFold 材料一并分发的文档（Documentation）。
> 该要求仅适用于“包含 OFold 材料”的手稿与补充材料，而不适用于仅与 OFold 一同分发但彼此独立的作品。
> 因此，在无额外许可的情况下，在手稿或补充材料包含或复制 OFold 材料的范围内，手稿与补充材料必须作为同一份 OFold 材料分发的一部分，依据许可证条款进行分发。
> 若你无法遵守许可证，则你不得在本协议项下于包含 OFold 材料的情况下分发该手稿或补充材料。

本节依据许可证第 7 节授予额外许可，用于作者希望在“手稿共享许可”下发布手稿的特定出版场景。
为避免疑义，本第 5 节中的额外许可仅适用于手稿文本与其他文档类材料。
该等额外许可不改变你所传播的任何 OFold 代码、模型权重或数据集所适用的许可证。
除非另有明确声明，否则你所传播的上述 OFold 材料仍受本协议约束。

> [!IMPORTANT]
> 若你依赖本第 5 节授予的任何额外许可，则第 4 节所述正式引用要求是该额外许可的条件。
> 本第 5 节授予的任何额外许可仍受第 6 节约束。

> [!TIP] 钻石开放获取（Diamond Open Access）
> 下述额外许可允许在钻石开放获取场所发表。

你可以在完全开放获取的期刊、会议或平台发表传播 OFold 材料的手稿。
该等场所不得向作者或读者收取费用。

手稿的公开版本必须以允许共享手稿的许可证发布。
你可以使用下列许可证之一。

- GNU 自由文档许可证（GFDL）
- 知识共享许可证（Creative Commons）
- OSI 认可许可证

该许可作为许可证第 7 节项下的额外许可授予。

> [!WARNING] 非营利（Non-Profit）
> 下述额外许可允许在特定非营利场所发表。

你可以在某些非营利期刊、会议或平台发表传播 OFold 材料的手稿。
该范围包括如下场所。

- eLife

该许可作为许可证第 7 节项下的额外许可授予。

> [!CAUTION] 封闭获取 / 作者付费（Closed-Access / Author-Fee）
> 封闭获取或作者付费场所往往使合规变得不可能。

我们不赞成在封闭获取或作者付费场所发表 OFold 材料。

若某出版场所的条款将阻止你就与发表相关而传播的任何 OFold 材料遵守许可证，则你必须在投稿或发表前与我们达成单独的书面许可协议。
该等协议可能包含共同作者身份或对项目的资金支持等条件。

<a id="zh-6-restrictions-on-publishing-research-papers-in-certain-venues"></a>

### 6. 在某些出版场所发表研究论文的限制

> [!IMPORTANT]
> 本节仅限制本 FAQ 授予的额外许可。
> 本节不限制你在[许可证](license.md)本身框架下的发表。
> 若你在发表中传播 OFold 材料并就该等材料遵守许可证，则第 6 节不适用。

因此，第 6 节仅约束第 5 节与第 8 节中的额外许可。
第 6 节亦约束任何引用或并入本 FAQ 的单独书面许可协议，除非该单独协议以书面形式明确声明不适用本节。

我们认为，免费和开放获取研究是机器学习社区的基石。
受《自然·机器智能》声明与持续的零成本开放获取文化启发，我们认为研究应该在没有作者或读者障碍的情况下普遍可访问。

以下出版场所采用封闭获取或作者付费模式，这与这些基本价值观相矛盾。
我们认为这种做法是机器学习研究传播演变中的倒退，会削弱社区推动开放协作与知识共享的努力。

- Nature Machine Intelligence

尽管有第 5 节与第 8 节的规定，本 FAQ 授予的任何额外许可均不授权你在上述场所投稿或发表传播 OFold 材料的手稿。
只有在你与我们另行签署单独书面许可协议，且该协议以明确条款允许你在不受本第 6 节限制的情况下发表时，你才可以在上述场所投稿或发表该等手稿。

我们强烈建议不要在上述场所发表传播 OFold 材料的作品。

<a id="zh-7-can-i-use-ofold-for-commercial-purposes"></a>

### 7. 我可以将 OFold 用于商业目的吗？

可以。
你可以在本协议条款下将 OFold 用于商业目的，前提是你遵守本协议。

若你传播经修改的 OFold 材料，则你必须提供许可证与本 FAQ 所要求的相应源代码（Corresponding Source）及相关工件。

在适用情况下，这包括第 3 节所澄清的训练数据与第 2 节所澄清的模型权重。

若你希望在商业使用中不按许可证公开上述材料，则你必须与我们达成单独的书面许可协议。
请通过 [license@valtech.ai](mailto:license@valtech.ai) 联系我们以获取更多信息。

<a id="zh-8-are-there-special-permissions-for-ofold-collaborators"></a>

### 8. OFold 协作者是否有特殊许可？

是的。
若你被 Valhalla 团队认可为协作者，则你有权依据[许可证](license.md)第 7 节获得以下额外许可。

> [!TIP] 内部网络使用豁免
> 尽管有许可证第 13 节的规定，协作者在其团队内部研发场景中使用经修改的 OFold 版本并通过计算机网络供团队成员远程交互时，可豁免向该等用户提供相应源代码（Corresponding Source）的义务。
> 该豁免不适用于外部用户、公开部署或传播（Conveyance）。

> [!TIP] 论文发表的扩展许可
> 协作者可以在任何同行评审的科学出版场所发表传播 OFold 材料的手稿，包括期刊与会议论文集，而不受访问模式或作者费用影响。
> 该扩展许可作为许可证第 7 节项下的额外许可授予。
> 该扩展许可仍受本 FAQ 第 6 节约束。
> 该扩展许可仅影响手稿与补充文档的许可方式，而不改变你所传播的任何 OFold 材料所适用的许可证。
> 作为该扩展许可的条件，你必须遵守第 4 节的致谢与引用要求。

> [!IMPORTANT] 与出版相关的源代码发布时间
> 该额外许可仅涉及与出版相关修改的公开发布时间点。
> 该额外许可并不延后你在传播时向接收者提供相应源代码的义务，也不延后你在第 13 节项下对网络远程交互用户提供相应源代码的义务。
> 若你的修改被用于手稿所描述的研究，则你必须在以下事件中最先发生者发生时，公开发布与该出版相关修改的相应源代码（Corresponding Source）。
>
> - 手稿在同行评审场所被正式接收发表。
> - 自手稿首次发布于公共预印本服务器起已过去 366 天。
>
> 你必须在首个适用触发事件发生时立即进行公开发布。
> 若修改的传播或网络远程交互与出版或预印本无关，则适用许可证的标准时间规则。

> [!NOTE] 协作者额外许可的一般条件
> 上述额外许可仅授予由 Valhalla 团队认可的活跃、受邀协作者。
> 上述额外许可不可转让且不可再许可。
> 除非上文明确修改，否则许可证与本 FAQ 的其他条款仍完全有效。
> Valhalla 团队可通过书面沟通按个案授予额外许可。

<a id="zh-9-how-can-i-use-ofold-if-my-organization-forbids-the-use-of-code-under-the-agpl-license"></a>

### 9. 如果我的组织禁止使用 AGPL 许可下的代码，我如何使用 OFold？

某些组织（例如 [Google](https://opensource.google/documentation/reference/using/agpl-policy)）禁止使用 AGPL 许可的代码。
若你所属组织不允许使用 AGPL 许可的软件，则你必须获得我们的单独许可方可使用 OFold。
如需申请单独许可，请通过 [license@valtech.ai](mailto:license@valtech.ai) 联系我们。

<a id="zh-10-do-we-make-updates-to-this-faq"></a>

### 10. 我们会更新此 FAQ 吗？

> [!TIP] 简而言之
> 是的，我们将根据需要更新本 FAQ，以保持对相关法律的合规。

我们可能不时更新本许可 FAQ。
更新版本将通过本页底部“最后修订时间（Last Revised Time）”的更新予以标示。
若我们作出任何重大变更，我们将通过在本页面发布新的许可 FAQ 的方式进行通知。
由于我们不会收集你的联系信息，我们无法向你进行直接通知。
我们建议你定期查阅本许可 FAQ，以了解你如何使用我们的数据、模型、代码、配置与文档。

最后修订时间：2026-12-27
