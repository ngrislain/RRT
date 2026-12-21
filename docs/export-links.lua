-- The output tree mirrors docs/. Keep links within that tree on the same
-- export format and leave links to repository files and URLs intact.
local source_directory = pandoc.path.directory(PANDOC_STATE.input_files[1])
local output_extension = FORMAT == "latex" and ".pdf" or ".html"

function Link(link)
  local path, fragment = link.target:match("^([^#?]+)(#?.*)$")
  if not path or not path:match("%.md$") or path:find(":", 1, true)
      or not pandoc.path.is_relative(path) then
    return
  end

  local source_parts = {"docs"}
  for part in source_directory:gmatch("[^/]+") do
    if part ~= "." then
      table.insert(source_parts, part)
    end
  end
  local target_parts = {table.unpack(source_parts)}
  for part in path:gmatch("[^/]+") do
    if part == ".." then
      table.remove(target_parts)
    elseif part ~= "." then
      table.insert(target_parts, part)
    end
  end
  if target_parts[1] ~= "docs" then
    return
  end

  local shared = 0
  while source_parts[shared + 1] and source_parts[shared + 1] == target_parts[shared + 1] do
    shared = shared + 1
  end
  local relative = string.rep("../", #source_parts - shared)
    .. table.concat(target_parts, "/", shared + 1)
  link.target = relative:gsub("%.md$", output_extension) .. fragment
  return link
end
