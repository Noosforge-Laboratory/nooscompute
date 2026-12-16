import { useCallback, useEffect, useState } from "react";
import { api, type Services, type Session, type Targets } from "./api";

/** The session and the services on this computer. Watching them sends nothing to Kaggle. */
export function useLocal() {
  const [session, setSession] = useState<Session>(), [services, setServices] = useState<Services>();
  const reload = useCallback(async () => {
    try {
      const [a, b] = await Promise.all([api<Session>("/session"), api<Services>("/services")]);
      setSession(a); setServices(b);
    } catch { /* App shows that the controller is gone. */ }
  }, []);
  useEffect(() => {
    void reload();
    const t = setInterval(reload, 2000);
    return () => clearInterval(t);
  }, [reload]);
  return { session, services, reload };
}

export function useTargets(): [Targets | undefined, () => Promise<void>] {
  const [targets, setTargets] = useState<Targets>();
  const reload = useCallback(async () => { try { setTargets(await api<Targets>("/targets")); } catch { /* App shows that the controller is gone. */ } }, []);
  useEffect(() => {
    void reload();
    const t = setInterval(reload, 3000);
    return () => clearInterval(t);
  }, [reload]);
  return [targets, reload];
}
