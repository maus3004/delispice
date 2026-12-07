// USC tab, pitch by pitch: a click on a log row selects that pitch. The rows have no Dash ids (a season's log has
// ~1,500 of them, and as pattern-matching components they froze the page whenever the log was redrawn), so one
// listener moves the highlight here and tells the server which row through the usc-pbp-click store.
document.addEventListener("click", function (e) {
    var row = e.target.closest && e.target.closest("#usc-pbp-log .pbp-row");
    if (!row || !window.dash_clientside || !window.dash_clientside.set_props) {
        return;
    }
    document.querySelectorAll("#usc-pbp-log .pbp-row.sel").forEach(function (r) { r.classList.remove("sel"); });
    row.classList.add("sel");
    window.dash_clientside.set_props("usc-pbp-click", {data: {i: Number(row.dataset.i), t: Date.now()}});
});
