# Enterprise AI Support Agent — ML Labeling Policy

**Document type:** Machine Learning Data Governance
**Version:** 1.0
**Status:** Proposed — Pending Review

## 1. Purpose

This document defines the intended labeling policy for support-ticket
classification in the Enterprise AI Support Agent.

It establishes consistent definitions for:

- Support queue classification.
- Ticket priority classification.
- Security incident routing.
- Service outage routing.
- Ambiguous and insufficient-information cases.
- Human review and label correction.

The policy is designed to improve dataset consistency, model reliability
and transparency in automated ticket classification.

### Important distinction

These definitions represent the intended routing policy of this project.
They are not verified descriptions of the original dataset's labeling
methodology.

Original dataset labels must not be silently changed to match this policy.
Corrections require evidence and explicit human approval.

---

## 2. Queue Classification

The system supports four queues.

### 2.1 IT Support

**Definition:**

Handles internal IT infrastructure, access management, networking,
endpoint administration, identity management and security incidents.

**Typical examples:**

- User cannot access an internal business application.
- VPN connectivity problems affecting employees.
- Firewall configuration and network access problems.
- Operating system and endpoint administration.
- Unauthorized access attempts.
- Malware detection and suspected security breaches.
- Medical or financial data access-control incidents.

**Routing principle:**

Issues involving organizational infrastructure, identity, access,
network administration or security should generally be assigned to
IT Support.

Security incidents must follow the organization's security escalation
process. The AI agent must not independently investigate or resolve
sensitive security incidents without the required authorization.

### 2.2 Product Support

**Definition:**

Handles questions and problems involving the usage, configuration,
features and expected behaviour of a specific product or service.

**Typical examples:**

- Questions about product features.
- Product configuration assistance.
- Subscription and product functionality questions.
- Documentation and usage guidance.
- Product-specific settings and compatibility information.
- Assistance understanding expected product behaviour.

**Routing principle:**

When the primary request concerns how to use or configure a product,
Product Support is generally appropriate.

A software defect or underlying infrastructure failure should not
automatically be classified as Product Support merely because it
affects a particular product.

### 2.3 Technical Support

**Definition:**

Handles technical malfunctions, software defects, application errors,
integration failures and technical troubleshooting.

**Typical examples:**

- Application crashes.
- Software bugs and unexpected errors.
- Database synchronization failures.
- API and system integration problems.
- Software compatibility issues.
- Performance degradation affecting an individual application.
- Technical troubleshooting requiring investigation.

**Routing principle:**

When the primary issue is a technical malfunction or defect,
Technical Support is generally appropriate.

Infrastructure-wide incidents and security incidents must follow
their respective routing rules instead.

### 2.4 Service Outages and Maintenance

**Definition:**

Handles confirmed or suspected broad service availability incidents,
major service disruptions and planned maintenance activities.

**Typical examples:**

- Multiple applications unavailable because of a shared service failure.
- Organization-wide SaaS service disruption.
- Cloud platform availability incidents.
- Widespread network or infrastructure outages.
- Planned maintenance notifications.
- Service degradation affecting multiple teams or customers.

**Routing principle:**

Use this queue when the primary issue is a broader service availability
incident rather than an isolated application defect.

An individual application crash does not automatically qualify as
a service outage.

---

## 3. Queue Routing Precedence

When a ticket appears to match multiple queues, use the following
decision principles:

1. Security incident:
   Route to IT Support and trigger the applicable security escalation.

2. Broad service availability incident:
   Route to Service Outages and Maintenance.

3. Organizational infrastructure, identity, access or networking issue:
   Route to IT Support.

4. Product usage, feature or configuration request:
   Route to Product Support.

5. Individual technical malfunction, defect or integration issue:
   Route to Technical Support.

These rules are decision guidelines, not a substitute for context.

If the ticket does not provide sufficient evidence to distinguish
between queues, mark it for human review.

Do not force a classification merely to produce a prediction.

---

## 4. Priority Classification

The system supports three priority labels:

- Low
- Medium
- High

Priority must reflect business impact and urgency rather than
technical complexity alone.

### 4.1 High Priority

**Definition:**

Issues requiring urgent attention because they significantly affect
business operations, critical services, security or important users.

**Typical indicators:**

- Critical business service unavailable.
- Widespread operational disruption.
- Security incident involving suspected unauthorized access.
- Sensitive data exposure or potential compromise.
- Major service outage affecting multiple teams.
- No reasonable workaround for a business-critical process.
- Severe customer impact.

**Expected handling:**

Prompt human assessment and escalation according to the applicable
incident-management process.

The AI system must not independently downgrade a potentially critical
security or service incident.

### 4.2 Medium Priority

**Definition:**

Issues causing meaningful operational disruption but with limited
scope, partial functionality or a reasonable workaround.

**Typical indicators:**

- Individual application functionality degraded.
- Integration failures affecting a limited workflow.
- Repeated errors affecting a team.
- Partial service disruption.
- Access problems affecting a limited group.
- Workarounds available but inefficient.

**Expected handling:**

Normal support investigation with appropriate prioritization.

### 4.3 Low Priority

**Definition:**

Requests or issues with limited operational impact and no significant
service disruption.

**Typical indicators:**

- General product usage questions.
- Documentation requests.
- Non-urgent configuration guidance.
- Feature information requests.
- Minor cosmetic defects.
- Planned improvements without immediate operational impact.

**Expected handling:**

Standard support queue processing.

---

## 5. Priority Decision Factors

Priority assessment should consider:

| Factor          | Assessment                                      |
| --------------- | ----------------------------------------------- |
| Business impact | How much business activity is affected?         |
| Urgency         | How quickly does the issue require attention?   |
| Scope           | One user, a team or an entire organization?     |
| Availability    | Is the affected service operational?            |
| Security        | Is there a suspected security or data incident? |
| Workaround      | Can users continue working safely?              |

No single keyword should determine priority.

For example, the word "urgent" alone is not sufficient evidence
for High priority.

Similarly, a technically complex issue is not automatically
High priority.

---

## 6. Security and Sensitive Incident Handling

Security-related incidents require special handling.

Examples include:

- Suspected malware intrusion.
- Unauthorized access.
- Data exposure.
- Credential compromise.
- Suspicious network activity.
- Compromised organizational systems.

The intended queue is IT Support.

Potentially serious security incidents must be escalated for human
assessment, even when the model predicts Low or Medium priority.

The AI system must not:

- Automatically dismiss security alerts.
- Downgrade suspected security incidents without review.
- Perform destructive remediation without approval.
- Expose sensitive incident details to unauthorized users.

---

## 7. Ambiguous and Insufficient-Information Cases

A ticket should be marked for human review when:

- Multiple queues are equally plausible.
- The description does not identify the affected system.
- Business impact is unclear.
- The ticket contains conflicting information.
- Security implications cannot be determined.
- The original label appears inconsistent with the evidence.
- The priority cannot be established reliably.

Do not invent missing context.

Human reviewers should record the reason for their decision.

---

## 8. Label Audit and Correction Rules

Every proposed label correction must retain the original label.

The review record should contain:

- Source row ID.
- Original label.
- Proposed label.
- Final approved label.
- Evidence from the ticket.
- Reviewer identity.
- Review timestamp.
- Approval status.
- Review notes.

### Permitted review outcomes

**Correct**

The original label is consistent with the policy.

**Incorrect**

The original label conflicts with the policy and sufficient
evidence supports another label.

**Ambiguous**

The available evidence supports multiple interpretations.

**Insufficient Information**

The ticket does not provide enough information for a reliable decision.

### Approval requirements

- Only explicitly approved corrections may enter curated training data.
- Ambiguous records must not be automatically relabeled.
- Insufficient-information records must not be automatically relabeled.
- Rejected and pending records must remain excluded from approved
  training corrections.
- Original source data must remain unchanged.
- All corrections must be traceable.

---

## 9. Model Evaluation Requirements

Queue classification should be evaluated using:

- Accuracy.
- Macro precision.
- Macro recall.
- Macro F1.
- Weighted F1.
- Per-class precision and recall.
- Confusion matrix.

Priority classification should use the same metrics.

Macro F1 is the primary model-selection metric because it gives
each class equal importance.

Additional evaluation should examine:

- Performance on individual classes.
- False routing patterns.
- High-priority tickets incorrectly predicted as Low.
- Security incidents incorrectly routed.
- Prediction uncertainty.
- Human-review requirements.

A high overall accuracy score alone does not establish operational
readiness.

---

## 10. Dataset Governance

The project must preserve:

1. Original raw dataset.
2. Processed dataset.
3. Human-reviewed audit records.
4. Approved corrections.
5. Curated training dataset.
6. Model evaluation reports.
7. Model manifests.

Every training experiment must record its dataset fingerprint,
model configuration, split information and evaluation metrics.

Training and test partitions must remain separated.

Test data must not be used for training, preprocessing vocabulary
fitting, feature selection or hyperparameter optimization.

---

## 11. Policy Limitations

This policy is a project-level starting point.

It does not define:

- Organization-specific SLA commitments.
- Contractual escalation times.
- Regulatory incident classifications.
- A complete severity and impact matrix.
- Customer-specific support agreements.

These require additional business requirements before production use.

---

## 12. Policy Change Management

Changes to queue definitions, priority definitions or routing rules
must be documented.

Each policy revision should include:

- Version number.
- Change date.
- Description of the change.
- Reason for the change.
- Reviewer or approver.
- Impact on existing labels and models.

Existing model evaluation results must not be presented as directly
comparable after a material change in labeling policy without
explaining the dataset and policy differences.

---

**End of Policy**
