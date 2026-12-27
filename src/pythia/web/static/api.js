// Requests to the Pythia server that served this page.

async function check(response) {
  if (response.ok) return response;
  let detail = `${response.status} ${response.statusText}`;
  try {
    const body = await response.json();
    if (typeof body.detail === "string") detail = body.detail;
  } catch {
    // Not JSON; the status line says enough.
  }
  throw new Error(detail);
}

/** Nothing answered, or the connection broke off. */
export class Offline extends Error {}

/** ``fetch``, saying what is wrong when nothing answers. */
async function request(path, options) {
  try {
    return await fetch(path, options);
  } catch (error) {
    throw error.name === "AbortError" ? error : new Offline("Pythia is not answering. Is the server still running?");
  }
}

export const get = async (path) => (await check(await request(path))).json();
export const remove = async (path) => (await check(await request(path, { method: "DELETE" }))).json();

/** Split a byte stream into server-sent events. Exported for tests. */
export async function* readEvents(chunks) {
  const decoder = new TextDecoder();
  let buffer = "";
  for await (const chunk of chunks) {
    buffer += decoder.decode(chunk, { stream: true }).replaceAll("\r", "");
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let type = "message";
      const data = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) type = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length) yield { type, data: JSON.parse(data.join("\n")) };
    }
  }
}

async function* bytes(body) {
  // ReadableStream is not async-iterable in every browser yet.
  const reader = body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      yield value;
    }
  } catch (error) {
    throw error.name === "AbortError" ? error : new Offline("The connection to Pythia was lost.");
  } finally {
    reader.cancel().catch(() => {});
  }
}

/** POST a body, or GET without one, and return `{events, runId}`. */
export async function stream(path, { body, signal } = {}) {
  const response = await request(path, {
    signal,
    ...(body && {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  });
  await check(response);
  return { events: readEvents(bytes(response.body)), runId: response.headers.get("X-Run-Id") };
}
