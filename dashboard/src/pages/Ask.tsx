import { Accordion, Alert, Badge, Button, Code, Group, Loader, Stack, Text, Textarea, Title, Tooltip, UnstyledButton } from "@mantine/core";
import { useState } from "react";

import { api, type AskAnswer, type AskStep } from "../api";
import { CHART } from "../theme";

// Example questions, each answerable from the stored results.
const EXAMPLES = [
  "Which vLLM version fixed first-token time at 4 users, and by how much?",
  "Is 0.14.0 a regression?",
  "Which commit made per-token time faster in the async bisect?",
  "How noisy is first-token time on the A10 between identical runs?",
];

// Ask (D91, D102): a plain-English question, the answer, and all of its working, so every
// number can be traced to the tool result it came from (D83's number check).
export function Ask() {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [answers, setAnswers] = useState<{ question: string; answer: AskAnswer }[]>([]); // newest first

  const ask = async (q: string) => {
    if (!q.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      const answer = await api.ask(q.trim());
      setAnswers((old) => [{ question: q.trim(), answer }, ...old]);
      setQuestion("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Stack gap="xl">
      <div>
        <span className="eyebrow">Analytics</span>
        <Title order={1}>Ask</Title>
        <Text c="dimmed" maw={920} mt={6}>
          Questions in plain English, answered by Claude Haiku with read-only access to the results. Every number in an
          answer is checked against what its tools returned; open the working to see where each came from. Under half a
          cent per question.
        </Text>
      </div>

      <section className="panel" style={{ padding: 24 }}>
        <Group align="flex-start" gap="md" wrap="nowrap">
          <Textarea
            className="ask-box"
            style={{ flex: 1 }}
            size="lg"
            autosize
            minRows={2}
            placeholder="e.g. Did any version make throughput worse at 1 user?"
            value={question}
            onChange={(e) => setQuestion(e.currentTarget.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                ask(question);
              }
            }}
            disabled={busy}
          />
          {/* Always solid green: an empty question just does nothing, rather than a button that vanishes. */}
          <Button size="lg" h={64} px={36} c="#000" fw={700} onClick={() => ask(question)} loading={busy}>
            Ask
          </Button>
        </Group>
        <span className="eyebrow" style={{ display: "block", marginTop: 20, marginBottom: 8 }}>Try one</span>
        <Group gap="sm">
          {EXAMPLES.map((q) => (
            <UnstyledButton key={q} className="ask-example" onClick={() => setQuestion(q)} disabled={busy}>
              {q}
            </UnstyledButton>
          ))}
        </Group>
      </section>

      {busy && (
        <Group gap="sm">
          <Loader size="sm" />
          <Text c="dimmed">Querying the results and checking the numbers…</Text>
        </Group>
      )}
      {error && <Alert color="red" title="The question failed">{error}</Alert>}

      {answers.map(({ question: q, answer }, i) => (
        <AnswerCard key={answers.length - i} question={q} answer={answer} />
      ))}
    </Stack>
  );
}

function AnswerCard({ question, answer }: { question: string; answer: AskAnswer }) {
  const bad = answer.numbers.filter((n) => !n.verified).length;
  return (
    <section className="panel" style={{ padding: 28 }}>
      <span className="eyebrow">Question</span>
      <Text size="lg" fw={600} mt={4}>{question}</Text>

      <Group gap="sm" mt="lg" mb="sm">
        <span className="eyebrow">Answer</span>
        {answer.numbers.length > 0 &&
          (bad === 0 ? (
            <Badge color="green" variant="light" radius={0}>All {answer.numbers.length} numbers found in tool results</Badge>
          ) : (
            <Badge color={CHART.worse} c="#000" variant="filled" radius={0}>{bad} number{bad === 1 ? "" : "s"} not in any tool result</Badge>
          ))}
        {answer.stopped && <Badge color="orange" radius={0}>Stopped at the 8-call limit</Badge>}
      </Group>
      <CheckedText text={answer.text} numbers={answer.numbers} />

      <Accordion variant="contained" mt="xl" radius={0} chevronPosition="left">
        <Accordion.Item value="working">
          <Accordion.Control>
            <Text fw={600}>Working: {answer.steps.length} tool call{answer.steps.length === 1 ? "" : "s"}</Text>
          </Accordion.Control>
          <Accordion.Panel>
            <Stack gap="md">
              {answer.steps.map((s, i) => <StepView key={i} n={i + 1} step={s} />)}
            </Stack>
          </Accordion.Panel>
        </Accordion.Item>
      </Accordion>

      <Text size="sm" c="dimmed" mt="md">
        {answer.calls} model call{answer.calls === 1 ? "" : "s"} · {answer.tokens.input.toLocaleString()} tokens in
        {answer.tokens.cache_read ? ` (${answer.tokens.cache_read.toLocaleString()} from cache)` : ""} ·{" "}
        {answer.tokens.output.toLocaleString()} out · {answer.cost_usd === null ? "cost unknown" : `$${answer.cost_usd.toFixed(4)}`}
      </Text>
    </section>
  );
}

// The answer with each checked number underlined: green if a tool result backs it, red if not.
function CheckedText({ text, numbers }: { text: string; numbers: AskAnswer["numbers"] }) {
  const parts: React.ReactNode[] = [];
  let at = 0;
  numbers.forEach((n, i) => {
    parts.push(text.slice(at, n.start));
    parts.push(
      <Tooltip key={i} label={n.verified ? "found in a tool result" : "not in any tool result"}>
        <span style={{
          borderBottom: `2px solid ${n.verified ? CHART.better : CHART.worse}`,
          background: n.verified ? undefined : "rgba(255, 90, 78, 0.18)",
          fontVariantNumeric: "tabular-nums",
        }}>
          {text.slice(n.start, n.end)}
        </span>
      </Tooltip>,
    );
    at = n.end;
  });
  parts.push(text.slice(at));
  return <Text size="lg" style={{ whiteSpace: "pre-wrap", lineHeight: 1.7 }}>{parts}</Text>;
}

// One tool call: what the model asked for, and exactly what it was shown back.
function StepView({ n, step }: { n: number; step: AskStep }) {
  const sql = typeof step.input.sql === "string" ? step.input.sql : null;
  return (
    <div>
      <Group gap="sm" mb={6}>
        <Text fw={700}>{n}.</Text>
        <Code fz="sm">{step.tool}</Code>
        {step.is_error && <Badge color={CHART.worse} c="#000" radius={0}>error, shown to the model</Badge>}
      </Group>
      <Code block fz="sm">{sql ?? JSON.stringify(step.input, null, 2)}</Code>
      <Text size="sm" c="dimmed" mt={8} mb={4}>Returned:</Text>
      <Code block fz="sm" style={{ maxHeight: 260, overflow: "auto" }}>{step.result}</Code>
    </div>
  );
}
