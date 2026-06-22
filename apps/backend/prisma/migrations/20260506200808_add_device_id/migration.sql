-- CreateTable
CREATE TABLE "BiometricSession" (
    "id" SERIAL NOT NULL,
    "externalId" TEXT NOT NULL,
    "deviceId" TEXT,
    "points" JSONB NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "BiometricSession_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "BiometricSession_externalId_key" ON "BiometricSession"("externalId");
