---
description: Rules for maintaining atomic tasks and updating tasks.md before making changes
alwaysApply: true
---

# `tasks.md` Management & Execution Strategy

Always review and update `tasks.md` **before taking any action or modifying code**.

## Core Task Principles

- **Atomic Changes:** Every task must represent a single, self-contained change to the codebase.
- **Always Stable:** Completing a task must leave the repository in a clean, stable, building, and testable state.
- **Plan to Task Mapping:** Break down high-level feature plans into granular, atomic tasks before execution begins.
- **Defenition of Done**: If a task is verified after implementation it is done UNLESS user rejects automatic verification and do it manually (ask this)
---

## Standard Task Format

When creating or modifying tasks in `tasks.md`, use the following structure:

```markdown
- [ ] [TASK-ID] **Short Title**
  - **Goal:** Brief description of what this change achieves.
  - **Scope:** File(s) or module(s) affected.
  - **E2E Verification**: Big changes & new features need verification. on planning think of it and wirte down its details, user may skip this step for small changes but always remind
```

Status Indicators
[ ] Pending
[-] Cancelled / Deprecated
[/] In Progress
[x] Completed
[v] Verified

# Style Guide
## OOP / SOLID Style Guide

When writing long-lived code, follow OOP manners and explicitly consider each SOLID principle.

## Prefer classes over sparse helpers

- Favor reusable classes with clear responsibilities over numerous one-off helper functions.
- Shared behavior belongs on a base/abstract class or a focused collaborator class — not a grab-bag `utils.py`.
- Stateless transforms may still be methods on a compiler/service class so they stay discoverable and overridable.

```python
# BAD — sparse helpers, hard to extend per vendor
def map_item(p): ...
def map_section(c): ...
def build_menu(products): ...

# GOOD — reusable type hierarchy
class BaseMenuCompiler(ABC):
    @abstractmethod
    def compile(self, menu: KoreMenu) -> dict: ...

class GrubhubMenuCompiler(BaseMenuCompiler):
    def compile(self, menu: KoreMenu) -> dict: ...

# an entity
class FoodMenu:
    ...
    @classmethod
    def from_api_response (...) -> Self:  # <-- BAD: SOLID S,D violation,
        ...
```

## SOLID checklist (apply each)

- **S**ingle responsibility: one class, one responsibility, one reason to change (e.g. parse Kore menu != talk to Grubhub HTTP).
- **O**pen/closed: extend via new subclasses/strategies.
- **L**iskov: subclasses honor the base contract, no surprise side effects.

- **I**nterface segregation: keep ABCs small; do not force unrelated methods onto every implementer.
- **D**ependency inversion: depend on abstractions (`BaseMenuCompiler`, repositories), not concrete vendors/clients, at orchestration boundaries. Only and only shared atts & methods among all the implementations of an interface live on the abstract interfaces; other ones will be private internal attrs/methods of the child classes.

## Practical rules

- Constructors take dependencies; methods do the work — avoid hidden global clients inside domain logic.
- If a module grows many unrelated functions, extract classes before adding more helpers.

# File structure

- Favor making rich namespaces over creating too many modules. Each code file should be <=1000 lines of code

# DB Related
All actions no matter read/write go to repo layer to have reusable queries in one place

## Class Hierarchy

When multiple classes belong to the same conceptual family and share **stable responsibilities, behavior, and requirements**, consider creating a shared base class or abstract class.

For example, if multiple Grubhub webhook handlers share validation, signature verification, event parsing, and error handling, extract that common behavior into a parent class.

Only use inheritance when there is a clear **is-a relationship** and the shared behavior has the same semantics across subclasses. If only behavior is reusable without a meaningful class relationship, prefer **composition or helper services**.

Keep the parent focused on genuinely shared behavior and avoid speculative or subclass-specific logic.

# Respect Clean Code Manners
- Use descriptive, meaningful names for variables, functions, classes, and constants. - Avoid vague names like data, obj, temp, or x unless their meaning is obvious from context.
- Follow existing project architecture, naming conventions, and coding patterns.
- Keep functions small, focused, and reusable. Avoid duplicated logic and unnecessary abstractions.
- Prefer readable, explicit code over clever shortcuts.
- Reuse existing services, utilities, and shared resources (e.g. application-level thread pools).
- Handle exceptions explicitly; never silently swallow errors.
- Avoid unnecessary dependencies and architectural changes.
- Inspect your changes before finishing. Run relevant tests and use `python -m py_compile` on modified Python files to catch syntax errors.

### Few-shot examples

**Good:** Reuse an existing executor.
```python
app.state.executor.submit(process_task, task_id)
```

**Bad:** Create a new executor per request.
```python
ThreadPoolExecutor().submit(process_task, task_id)
```

**Good:** Handle expected exceptions explicitly.
```python
except TimeoutError:
    logger.warning("Operation timed out")
    raise
```

**Bad:** Silently swallow exceptions.
```python
except Exception:
    pass
```