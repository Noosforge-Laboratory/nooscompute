//! When to tell the user that a GPU session is about to end or getting expensive.
use crate::ProviderKind;
use serde::Serialize;

/// Kaggle's documented limit for one GPU session.
pub const KAGGLE_SESSION_HOURS: f64 = 12.0;

#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub session_hours: Option<f64>,
    pub quota_left_hours: Option<f64>,
    pub price_per_hour: Option<f64>,
    pub budget: Option<f64>,
    pub lost: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Reminder {
    /// Stays the same while the same thing is true, so that it is announced once.
    pub key: &'static str,
    pub urgent: bool,
    pub text: String,
}

impl Usage {
    /// An estimate: what the user said it costs, times how long the machine has been up.
    pub fn cost(&self) -> Option<f64> {
        Some(self.price_per_hour? * self.session_hours?)
    }
}

pub fn reminders(kind: ProviderKind, u: &Usage) -> Vec<Reminder> {
    let mut found = Vec::new();
    let mut add = |key, urgent, text| found.push(Reminder { key, urgent, text });
    if u.lost {
        add("lost", true, "The session no longer answers. Choose another GPU to continue from the last save.".into());
    }
    if kind == ProviderKind::Kaggle {
        if let Some(minutes) = u.session_hours.map(|h| (KAGGLE_SESSION_HOURS - h) * 60.0) && !u.lost {
            if minutes <= 15.0 {
                add("ends-15", true, format!("Kaggle ends this session in about {:.0} minutes.", minutes.max(0.0)));
            } else if minutes <= 60.0 {
                add("ends-60", false, format!("Kaggle ends this session in about {minutes:.0} minutes."));
            }
        }
        match u.quota_left_hours {
            Some(h) if h <= 0.0 => add("quota-0", true, "This week's Kaggle GPU hours are used up.".into()),
            Some(h) if h < 2.0 => add("quota-2", false, format!("{h:.1} Kaggle GPU hours are left this week.")),
            _ => {}
        }
    }
    if let (Some(cost), Some(budget)) = (u.cost(), u.budget) {
        if cost >= budget {
            add("budget", true, format!("This machine has cost about {cost:.2}, which reaches your limit of {budget:.2}. Stop it at its provider when you are done."));
        } else if cost >= 0.8 * budget {
            add("budget-80", false, format!("This machine has cost about {cost:.2} of your limit of {budget:.2}."));
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(kind: ProviderKind, u: Usage) -> Vec<&'static str> {
        reminders(kind, &u).iter().map(|r| r.key).collect()
    }
    fn after(hours: f64) -> Usage {
        Usage { session_hours: Some(hours), ..Usage::default() }
    }

    #[test]
    fn kaggle_session_and_quota() {
        use ProviderKind::Kaggle;
        assert!(keys(Kaggle, after(10.9)).is_empty());
        assert_eq!(keys(Kaggle, after(11.01)), ["ends-60"]);
        assert_eq!(keys(Kaggle, after(11.76)), ["ends-15"]);
        assert_eq!(keys(Kaggle, Usage { quota_left_hours: Some(1.9), ..Usage::default() }), ["quota-2"]);
        assert_eq!(keys(Kaggle, Usage { quota_left_hours: Some(0.0), ..Usage::default() }), ["quota-0"]);
        assert!(keys(Kaggle, Usage::default()).is_empty(), "unknown values are not alarms");
        assert_eq!(keys(Kaggle, Usage { lost: true, ..after(11.9) }), ["lost"]);
    }

    #[test]
    fn rented_machines_have_a_budget_and_no_time_limit() {
        use ProviderKind::Ssh;
        let at = |h| Usage { price_per_hour: Some(0.5), budget: Some(5.0), ..after(h) };
        assert!(keys(Ssh, at(7.9)).is_empty());
        assert_eq!(keys(Ssh, at(8.1)), ["budget-80"]);
        assert_eq!(keys(Ssh, at(10.0)), ["budget"]);
        assert!(keys(Ssh, after(100.0)).is_empty());
        assert_eq!(after(3.0).cost(), None);
    }
}
