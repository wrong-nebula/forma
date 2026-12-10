import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createInterface, type Interface } from "node:readline";

export interface McpToolReply {
  isError: boolean;
  text: string;
  imageCount: number;
  rawError?: { code: number; message: string };
}

export class McpProcess {
  private child: ChildProcessWithoutNullStreams;
  private rl: Interface;
  private nextId = 1;
  private lineQueue: string[] = [];
  private waiters: Array<{ resolve: (line: string) => void; reject: (err: Error) => void }> = [];
  private closedError: Error | null = null;
  private stderrBuf = "";

  constructor(cmd: string, args: string[] = [], env?: Record<string, string | undefined>) {
    this.child = spawn(cmd, args, {
      stdio: ["pipe", "pipe", "pipe"],
      env: env ? { ...process.env, ...env } : process.env,
    });
    this.child.stderr.on("data", (chunk: Buffer) => {
      this.stderrBuf += chunk.toString("utf8");
      if (this.stderrBuf.length > 8192) {
        this.stderrBuf = this.stderrBuf.slice(-8192);
      }
    });
    this.rl = createInterface({ input: this.child.stdout, crlfDelay: Infinity });
    this.rl.on("line", (line) => {
      const waiter = this.waiters.shift();
      if (waiter) {
        waiter.resolve(line);
      } else {
        this.lineQueue.push(line);
      }
    });
    const failAll = (err: Error) => {
      this.closedError = err;
      while (this.waiters.length > 0) {
        this.waiters.shift()!.reject(err);
      }
    };
    this.child.on("error", (err) => failAll(err));
    this.child.on("close", (code, signal) => {
      failAll(
        new Error(
          `MCP process exited unexpectedly (code=${code}, signal=${signal}): ${this.stderrBuf.trim()}`,
        ),
      );
    });
  }

  private readLine(): Promise<string> {
    if (this.lineQueue.length > 0) {
      return Promise.resolve(this.lineQueue.shift()!);
    }
    if (this.closedError) {
      return Promise.reject(this.closedError);
    }
    return new Promise((resolve, reject) => {
      this.waiters.push({ resolve, reject });
    });
  }

  async request(method: string, params: Record<string, unknown> = {}): Promise<any> {
    const id = this.nextId++;
    const payload = JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n";
    this.child.stdin.write(payload);
    const line = await this.readLine();
    return JSON.parse(line);
  }

  async initialize(): Promise<void> {
    await this.request("initialize", {
      protocolVersion: "2024-11-05",
      capabilities: {},
      clientInfo: { name: "tear-model", version: "0.1.0" },
    });
  }

  async callTool(name: string, args: Record<string, unknown> = {}): Promise<McpToolReply> {
    const resp = await this.request("tools/call", { name, arguments: args });
    if (resp.error) {
      return {
        isError: true,
        text: resp.error.message ?? JSON.stringify(resp.error),
        imageCount: 0,
        rawError: resp.error,
      };
    }
    const content = Array.isArray(resp.result?.content) ? resp.result.content : [];
    const textParts = content
      .filter((c: any) => c.type === "text")
      .map((c: any) => stripTimings(String(c.text ?? "")));
    const imageCount = content.filter((c: any) => c.type === "image").length;
    return {
      isError: Boolean(resp.result?.isError),
      text: textParts.join("\n"),
      imageCount,
    };
  }

  async close(): Promise<void> {
    try {
      this.child.stdin.end();
    } catch {
      // ignore
    }
    this.rl.close();
    if (!this.child.killed && this.child.exitCode === null) {
      this.child.kill("SIGTERM");
    }
  }
}

export function stripTimings(text: string): string {
  return text.replace(/\[\d+\.\d+ms\]/g, "[<ms>]");
}
