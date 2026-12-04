// Vercel Web Analytics (visits and page views). The script it feeds only exists on Vercel.
window.va = window.va || function () { (window.vaq = window.vaq || []).push(arguments); };
// Report pages without "?team=…" / "?league=…", so FPL IDs aren't sent to analytics.
window.va("beforeSend", (event) => ({ ...event, url: event.url.split(/[?#]/)[0] }));
