import { BiometricChunk } from '@human-metrics/shared-types';

declare global {
    interface Window {
        sendBiometricChunk: (chunk: BiometricChunk) => boolean;
    }
}

export {};
