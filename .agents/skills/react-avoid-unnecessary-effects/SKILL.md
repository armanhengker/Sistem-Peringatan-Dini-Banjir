---
name: react-avoid-unnecessary-effects
description: Audit, refactor, and write React components without unnecessary useEffect hooks. Use when reviewing React code, refactoring components, debugging cascading renders, or implementing derived state, prop-based state resets, event handlers, parent notifications, external store subscriptions, and race-condition-safe data fetching in React.
---
# React: Avoid Unnecessary Effects

Guide for writing and refactoring React components to eliminate redundant `useEffect` calls, prevent cascading renders, and keep data flow predictable.

## When to Use

- Reviewing or refactoring React components that use `useEffect`
- Writing new React components that compute derived values from props or state
- Resetting or adjusting component state when a prop changes
- Handling user interactions, form submissions, or parent state notifications
- Subscribing to browser APIs or external stores, or fetching data inside components

## Core Decision Workflow

Before writing or keeping a `useEffect`, ask **why** the code needs to run:

1. **Does it transform data for rendering?** Remove the Effect and compute it directly at the top level of the component during render.
2. **Is it triggered by a specific user interaction?** Move it into the corresponding event handler (or a shared helper called by event handlers).
3. **Does it synchronize with an external system** (network, browser DOM, non-React widget, external store)? Keep it in an Effect (or `useSyncExternalStore`), and add cleanup if needed.

## Refactoring Patterns

### 1. Derive Values During Render (No Redundant State)

Do not store values in state that can be computed from existing props or state, and do not sync them via `useEffect`.

- **Default:** Compute directly during render (`const fullName = firstName + ' ' + lastName;`).
- **Expensive calculations:** Wrap pure calculations in `useMemo(() => compute(a, b), [a, b])` only if profiling shows noticeable lag (e.g., iterating over thousands of items) and unrelated state triggers frequent re-renders.

### 2. Reset or Adjust State on Prop Change

- **Reset all state when an entity changes:** Split the component and pass a changing `key` to the inner component (`<Profile key={userId} userId={userId} />`). React recreates the subtree and resets all state automatically.
- **Adjust partial state:** Prefer storing an identifier (such as `selectedId`) and deriving the full item during render (`items.find(i => i.id === selectedId) ?? null`) rather than resetting state on prop change.

### 3. Keep Event Logic in Event Handlers

Logic caused by a user action (button click, form submit, drag end) belongs in the event handler, not in an Effect watching state changes.

- **Shared event logic:** Extract a plain function inside the component and call it from multiple handlers (`handleBuyClick`, `handleCheckoutClick`) instead of triggering a side effect from state in `useEffect`.
- **Form submissions:** Send `POST` requests directly in `onSubmit` handlers. Keep `useEffect` only for logic caused by the component being *displayed* (e.g., page-view analytics).
- **Avoid Effect chains:** Never chain `useEffect` hooks where one `setState` triggers another Effect's `setState`. Compute next states together inside the event handler and derive flags during render.

### 4. Parent-Child Communication and Lifting State

- **Notify parent on change:** Update local state and call `onChange(nextValue)` inside the same event handler so React batches both updates into a single render pass. Better yet, lift state up and make the child controlled via props.
- **Pass data upward:** Fetch data in the parent and pass it down as props instead of fetching in a child and pushing data up via `useEffect`.

### 5. App Initialization, External Stores, and Data Fetching

- **App-wide one-time init:** Guard module-level or root initialization with a top-level boolean flag (`let didInit = false;`) so Strict Mode remounts in development do not execute one-time auth or storage setup twice.
- **External store subscriptions:** Replace manual `addEventListener` + `useEffect` state syncing with `useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot)`.
- **Data fetching in Effects:** When fetching in `useEffect` without a framework data layer, always include a cleanup flag (`let ignore = false; ... return () => { ignore = true; };`) to prevent race conditions from out-of-order responses.

## Gotchas

- **Cascading renders:** Calling `setState` inside `useEffect` forces React to commit stale UI first and immediately run a second render pass.
- **Strict Mode double-execution:** Effects run twice on mount in development; any Effect that breaks when run twice has missing cleanup or belongs in an event handler or module init guard.
- **Stale state snapshots in handlers:** Inside an event handler, state variables hold the snapshot from that render. Calculate `const nextValue = count + 1` locally when reusing the updated value in the same handler.
