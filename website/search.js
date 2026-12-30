// Use the same terms and matching rules in both course lists.
function matchesCourse(link, query) {
  const tags = link.dataset.tags.toLowerCase();
  return query.trim().toLowerCase().split(/\s+/).every(term => {
    if (/^[dp]?[0-9]{2}$/.test(term)) return link.dataset.number?.toLowerCase() === term;
    if (["ml","dl","ts","rf"].includes(term)) return tags.split(/[^a-z0-9]+/).includes(term);
    return tags.includes(term);
  });
}
