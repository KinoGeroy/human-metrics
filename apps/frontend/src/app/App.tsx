import { useEffect, useMemo, useRef, useState } from 'react';
import { useTrackMetricsQuery } from '../shared/api/baseApi';
import { BiometricCollector } from '../shared/api/biometric/BiometricCollector';
import './app.css';

const TASKS = [
    'Плавно обведите указателем рабочую область по кругу.',
    'Нажмите цели по порядку: 1, 2, 3, 4.',
    'Введите показанную фразу в текстовое поле.',
    'Проведите указателем по зигзагообразной траектории.',
];

function persistentDeviceId() {
    const saved = localStorage.getItem('biometric_device_instance_id');
    if (saved) return saved;
    const id = window.crypto.randomUUID();
    localStorage.setItem('biometric_device_instance_id', id);
    return id;
}

function participantCode(value: string) {
    return value.trim().toLowerCase().replace(/[^a-zа-я0-9_-]+/gi, '-').slice(0, 32);
}

function App() {
    useTrackMetricsQuery('');
    const collectorRef = useRef<BiometricCollector | null>(null);
    const deviceInstanceId = useMemo(persistentDeviceId, []);
    const [participant, setParticipant] = useState('');
    const [consent, setConsent] = useState(false);
    const [sessionId, setSessionId] = useState('');
    const [task, setTask] = useState(0);
    const [points, setPoints] = useState(0);
    const [phrase, setPhrase] = useState('');
    const [targets, setTargets] = useState<number[]>([]);
    const [finished, setFinished] = useState(false);

    useEffect(() => () => collectorRef.current?.destroy(), []);

    const startSession = () => {
        const code = participantCode(participant);
        if (!code || !consent) return;
        collectorRef.current?.destroy();
        const sid = `human__${code}__${deviceInstanceId}__${window.crypto.randomUUID()}`;
        const deviceId = `device=${deviceInstanceId}|ua=${navigator.userAgent}`;
        sessionStorage.setItem('biometric_sid', sid);
        collectorRef.current = new BiometricCollector(sid, deviceId, (count) => {
            setPoints((current) => current + count);
        });
        setSessionId(sid);
        setTask(0);
        setPoints(0);
        setPhrase('');
        setTargets([]);
        setFinished(false);
    };

    const finishSession = async () => {
        await collectorRef.current?.finish();
        collectorRef.current = null;
        setFinished(true);
    };

    const resetSession = () => {
        setSessionId('');
        setFinished(false);
        setConsent(false);
        setTask(0);
        setPoints(0);
        setTargets([]);
        setPhrase('');
    };

    const selectTarget = (value: number) => {
        if (targets.includes(value)) return;
        const next = [...targets, value];
        setTargets(next);
        if (next.length === 4) setTask((current) => Math.max(current, 2));
    };

    if (!sessionId) {
        return (
            <main className="shell">
                <section className="setup">
                    <div>
                        <p className="eyebrow">Сбор телеметрии</p>
                        <h1>Новая сессия</h1>
                        <p className="muted">Используйте один и тот же код для трёх сессий одного участника.</p>
                    </div>
                    <label>
                        Код участника
                        <input
                            value={participant}
                            onChange={(event) => setParticipant(event.target.value)}
                            placeholder="Например, p01"
                            autoComplete="off"
                        />
                    </label>
                    <label className="consent">
                        <input
                            type="checkbox"
                            checked={consent}
                            onChange={(event) => setConsent(event.target.checked)}
                        />
                        <span>Участник согласен на анонимный сбор движений указателя.</span>
                    </label>
                    <button className="primary" disabled={!participantCode(participant) || !consent} onClick={startSession}>
                        Начать сессию
                    </button>
                    <p className="device">Устройство: {deviceInstanceId.slice(0, 8)}</p>
                </section>
            </main>
        );
    }

    if (finished) {
        return (
            <main className="shell">
                <section className="complete">
                    <p className="eyebrow">Сессия сохранена</p>
                    <h1>{points} событий</h1>
                    <p className="muted">Код участника: {participantCode(participant)}</p>
                    <button className="primary" onClick={resetSession}>Следующая сессия</button>
                </section>
            </main>
        );
    }

    return (
        <main className="workspace">
            <header>
                <div>
                    <p className="eyebrow">Участник {participantCode(participant)}</p>
                    <h1>Сессия взаимодействия</h1>
                </div>
                <div className="counter"><strong>{points}</strong><span>событий</span></div>
            </header>

            <section className="taskbar">
                <span>{task + 1} / {TASKS.length}</span>
                <p>{TASKS[task]}</p>
                <button
                    className="next"
                    onClick={() => setTask((current) => Math.min(current + 1, TASKS.length - 1))}
                    disabled={task === TASKS.length - 1}
                    aria-label="Следующее задание"
                >
                    →
                </button>
            </section>

            <section className="movement" aria-label="Рабочая область движения">
                <div className="path">Начните здесь</div>
                {[1, 2, 3, 4].map((value) => (
                    <button
                        key={value}
                        className={`target target-${value} ${targets.includes(value) ? 'hit' : ''}`}
                        onClick={() => selectTarget(value)}
                        aria-label={`Цель ${value}`}
                    >
                        {value}
                    </button>
                ))}
                <div className="zigzag" />
            </section>

            <section className="inputRow">
                <label>
                    Контрольная фраза
                    <input
                        value={phrase}
                        onChange={(event) => {
                            setPhrase(event.target.value);
                            if (event.target.value.length >= 18) setTask((current) => Math.max(current, 3));
                        }}
                        placeholder="Поведенческая биометрия"
                    />
                </label>
                <button
                    className="finish"
                    onClick={finishSession}
                    disabled={points < 80 || targets.length < 4 || phrase.length < 18}
                >
                    Завершить
                </button>
            </section>
        </main>
    );
}

export default App;
