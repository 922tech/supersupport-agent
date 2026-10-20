/**
 * MCP-over-HTTP for the harness agent: initialize / tools/list / tools/call.
 * Full CRUD on intro_calls. Harness discovers tools via tools/list and invokes
 * them with tools/call (no local @tool wrappers for these).
 */
import {
  Body,
  Controller,
  Headers,
  Post,
  UnauthorizedException,
} from "@nestjs/common";
import { ConfigService } from "@nestjs/config";
import { IntroCallsService } from "./intro-calls.service";

const TOOLS = [
  {
    name: "create_intro_call",
    description:
      "Create an intro / discovery call request. Requires email, 2–3 availability " +
      "windows, timezone, and preferred meeting channel. Call when the user is ready " +
      "to book — do not invent missing fields.",
    inputSchema: {
      type: "object",
      properties: {
        email: { type: "string", description: "Best contact email" },
        availability: {
          type: "string",
          description: "2–3 availability windows, human-readable",
        },
        timezone: { type: "string", description: "IANA or clear TZ label" },
        channel: {
          type: "string",
          description: "Preferred meeting channel (zoom, meet, phone, …)",
        },
        notes: { type: "string", description: "Optional extra context" },
        status: { type: "string", description: "Optional status (default pending)" },
        session_id: { type: "string" },
        user_id: { type: "string" },
      },
      required: ["email", "availability", "timezone", "channel"],
    },
  },
  {
    name: "get_intro_call",
    description: "Fetch one intro-call record by id.",
    inputSchema: {
      type: "object",
      properties: {
        id: { type: "string", description: "Intro call id" },
      },
      required: ["id"],
    },
  },
  {
    name: "list_intro_calls",
    description:
      "List intro-call leads. Pass user_id to scope to one user; omit for recent global list.",
    inputSchema: {
      type: "object",
      properties: {
        user_id: { type: "string" },
        limit: { type: "number" },
      },
    },
  },
  {
    name: "update_intro_call",
    description:
      "Update an intro-call (email, availability, timezone, channel, notes, status). " +
      "Only send fields that should change.",
    inputSchema: {
      type: "object",
      properties: {
        id: { type: "string", description: "Intro call id" },
        email: { type: "string" },
        availability: { type: "string" },
        timezone: { type: "string" },
        channel: { type: "string" },
        notes: { type: "string" },
        status: {
          type: "string",
          description: "e.g. pending, contacted, scheduled, cancelled",
        },
      },
      required: ["id"],
    },
  },
  {
    name: "delete_intro_call",
    description: "Permanently delete an intro-call record by id.",
    inputSchema: {
      type: "object",
      properties: {
        id: { type: "string", description: "Intro call id" },
      },
      required: ["id"],
    },
  },
];

@Controller("mcp/intro-calls")
export class IntroCallsMcpController {
  constructor(
    private readonly introCalls: IntroCallsService,
    private readonly config: ConfigService,
  ) {}

  @Post()
  async handle(
    @Body()
    body: {
      jsonrpc?: string;
      id?: string | number;
      method?: string;
      params?: Record<string, unknown>;
    },
    @Headers("x-harness-key") harnessKey?: string,
  ) {
    this.assertKey(harnessKey);
    const id = body.id ?? 1;
    const method = body.method || "";

    if (method === "initialize") {
      return {
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2024-11-05",
          capabilities: { tools: {} },
          serverInfo: { name: "supersupport-intro-calls", version: "0.2.0" },
        },
      };
    }
    if (method === "notifications/initialized") {
      return { jsonrpc: "2.0", id, result: {} };
    }
    if (method === "tools/list") {
      return { jsonrpc: "2.0", id, result: { tools: TOOLS } };
    }
    if (method === "tools/call") {
      const params = body.params || {};
      const name = String(params.name || "");
      const args = (params.arguments || {}) as Record<string, unknown>;
      try {
        const text = await this.callTool(name, args);
        return {
          jsonrpc: "2.0",
          id,
          result: {
            content: [{ type: "text", text }],
            isError: false,
          },
        };
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e);
        return {
          jsonrpc: "2.0",
          id,
          result: {
            content: [{ type: "text", text: message }],
            isError: true,
          },
        };
      }
    }
    return {
      jsonrpc: "2.0",
      id,
      error: { code: -32601, message: `Method not found: ${method}` },
    };
  }

  private async callTool(
    name: string,
    args: Record<string, unknown>,
  ): Promise<string> {
    if (name === "create_intro_call") {
      const email = String(args.email || "").trim();
      const availability = String(args.availability || "").trim();
      const timezone = String(args.timezone || "").trim();
      const channel = String(args.channel || "").trim();
      if (!email || !availability || !timezone || !channel) {
        throw new Error(
          "email, availability, timezone, and channel are required",
        );
      }
      const row = await this.introCalls.create({
        email,
        availability,
        timezone,
        channel,
        notes: args.notes != null ? String(args.notes) : undefined,
        status: args.status != null ? String(args.status) : undefined,
        sessionId: args.session_id ? String(args.session_id) : undefined,
        userId: args.user_id ? String(args.user_id) : undefined,
      });
      return JSON.stringify({ ok: true, introCall: serialize(row) });
    }

    if (name === "get_intro_call") {
      const id = String(args.id || "").trim();
      if (!id) throw new Error("id is required");
      const row = await this.introCalls.getById(id);
      return JSON.stringify({ ok: true, introCall: serialize(row) });
    }

    if (name === "list_intro_calls") {
      const userId = args.user_id ? String(args.user_id).trim() : "";
      const limit = Math.max(1, Math.min(Number(args.limit) || 50, 100));
      const rows = userId
        ? await this.introCalls.listForUser(userId, limit)
        : await this.introCalls.listAll(limit);
      return JSON.stringify({
        ok: true,
        introCalls: rows.map(serialize),
      });
    }

    if (name === "update_intro_call") {
      const id = String(args.id || "").trim();
      if (!id) throw new Error("id is required");
      const row = await this.introCalls.update(id, {
        email: args.email != null ? String(args.email) : undefined,
        availability:
          args.availability != null ? String(args.availability) : undefined,
        timezone: args.timezone != null ? String(args.timezone) : undefined,
        channel: args.channel != null ? String(args.channel) : undefined,
        notes: args.notes != null ? String(args.notes) : undefined,
        status: args.status != null ? String(args.status) : undefined,
      });
      return JSON.stringify({ ok: true, introCall: serialize(row) });
    }

    if (name === "delete_intro_call") {
      const id = String(args.id || "").trim();
      if (!id) throw new Error("id is required");
      const result = await this.introCalls.remove(id);
      return JSON.stringify(result);
    }

    throw new Error(`Unknown tool: ${name}`);
  }

  private assertKey(harnessKey?: string): void {
    const expected = (this.config.get<string>("HARNESS_API_KEY") || "").trim();
    if (!expected) return;
    if (harnessKey !== expected) {
      throw new UnauthorizedException("Invalid or missing X-Harness-Key");
    }
  }
}

function serialize(row: {
  id: string;
  userId: string | null;
  sessionId: string | null;
  email: string;
  availability: string;
  timezone: string;
  channel: string;
  notes: string | null;
  status: string;
  createdAt: Date;
  updatedAt: Date;
}) {
  return {
    id: row.id,
    userId: row.userId,
    sessionId: row.sessionId,
    email: row.email,
    availability: row.availability,
    timezone: row.timezone,
    channel: row.channel,
    notes: row.notes,
    status: row.status,
    createdAt: row.createdAt.toISOString(),
    updatedAt: row.updatedAt.toISOString(),
  };
}
