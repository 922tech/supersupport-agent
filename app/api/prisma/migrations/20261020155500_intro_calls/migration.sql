-- CreateTable
CREATE TABLE IF NOT EXISTS "intro_calls" (
    "id" TEXT NOT NULL,
    "userId" TEXT,
    "sessionId" TEXT,
    "email" TEXT NOT NULL,
    "availability" TEXT NOT NULL,
    "timezone" TEXT NOT NULL,
    "channel" TEXT NOT NULL,
    "notes" TEXT,
    "status" TEXT NOT NULL DEFAULT 'pending',
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "intro_calls_pkey" PRIMARY KEY ("id")
);

CREATE INDEX IF NOT EXISTS "intro_calls_userId_createdAt_idx" ON "intro_calls"("userId", "createdAt");
CREATE INDEX IF NOT EXISTS "intro_calls_status_createdAt_idx" ON "intro_calls"("status", "createdAt");
